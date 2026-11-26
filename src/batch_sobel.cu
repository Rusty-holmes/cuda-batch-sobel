#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int kBlockSize = 256;

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t status = (call);                                             \
    if (status != cudaSuccess) {                                             \
      throw std::runtime_error(std::string("CUDA error: ") +                \
                               cudaGetErrorString(status));                  \
    }                                                                        \
  } while (false)

struct Image {
  fs::path path;
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> pixels;
};

std::string ReadToken(std::istream& input) {
  std::string token;
  char character = '\0';

  while (input.get(character)) {
    if (std::isspace(static_cast<unsigned char>(character))) {
      continue;
    }
    if (character == '#') {
      input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
      continue;
    }
    token.push_back(character);
    break;
  }

  while (input.get(character)) {
    if (std::isspace(static_cast<unsigned char>(character))) {
      break;
    }
    token.push_back(character);
  }

  if (token.empty()) {
    throw std::runtime_error("Unexpected end of PGM header");
  }
  return token;
}

Image LoadPgm(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Could not open input image: " + path.string());
  }

  if (ReadToken(input) != "P5") {
    throw std::runtime_error("Only binary P5 PGM images are supported: " +
                             path.string());
  }

  Image image;
  image.path = path;
  image.width = std::stoi(ReadToken(input));
  image.height = std::stoi(ReadToken(input));
  const int max_value = std::stoi(ReadToken(input));
  if (image.width <= 0 || image.height <= 0 || max_value != 255) {
    throw std::runtime_error("Invalid dimensions or max value in: " +
                             path.string());
  }

  const std::size_t pixel_count = static_cast<std::size_t>(image.width) *
                                  static_cast<std::size_t>(image.height);
  image.pixels.resize(pixel_count);
  input.read(reinterpret_cast<char*>(image.pixels.data()),
             static_cast<std::streamsize>(pixel_count));
  if (input.gcount() != static_cast<std::streamsize>(pixel_count)) {
    throw std::runtime_error("Image pixel data is truncated: " + path.string());
  }
  return image;
}

void SavePgm(const fs::path& path, const std::uint8_t* pixels, int width,
             int height) {
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("Could not write output image: " + path.string());
  }
  output << "P5\n" << width << ' ' << height << "\n255\n";
  output.write(reinterpret_cast<const char*>(pixels),
               static_cast<std::streamsize>(width) * height);
  if (!output) {
    throw std::runtime_error("Failed while writing output image: " +
                             path.string());
  }
}

void PrintUsage(const char* program) {
  std::cout << "Usage: " << program
            << " --input DIR --output DIR [--device N]\n"
               "Batch-process all same-sized binary P5 PGM images in DIR "
               "with a CUDA Sobel edge kernel.\n";
}

struct Options {
  fs::path input_dir;
  fs::path output_dir;
  int device = 0;
};

Options ParseArguments(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string argument(argv[index]);
    if (argument == "--help" || argument == "-h") {
      PrintUsage(argv[0]);
      std::exit(0);
    }
    if (index + 1 >= argc) {
      throw std::runtime_error("Missing value for argument: " + argument);
    }
    const std::string value(argv[++index]);
    if (argument == "--input") {
      options.input_dir = value;
    } else if (argument == "--output") {
      options.output_dir = value;
    } else if (argument == "--device") {
      options.device = std::stoi(value);
    } else {
      throw std::runtime_error("Unknown argument: " + argument);
    }
  }

  if (options.input_dir.empty() || options.output_dir.empty()) {
    PrintUsage(argv[0]);
    throw std::runtime_error("Both --input and --output are required");
  }
  if (!fs::is_directory(options.input_dir)) {
    throw std::runtime_error("Input directory does not exist: " +
                             options.input_dir.string());
  }
  return options;
}

__global__ void SobelBatchKernel(const std::uint8_t* input,
                                 std::uint8_t* output, int width, int height,
                                 int pixels_per_image, int total_pixels) {
  const int global_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (global_index >= total_pixels) {
    return;
  }

  const int image_index = global_index / pixels_per_image;
  const int local_index = global_index - image_index * pixels_per_image;
  const int x = local_index % width;
  const int y = local_index / width;
  const int image_offset = image_index * pixels_per_image;

  if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
    output[global_index] = 0;
    return;
  }

  const std::uint8_t* image = input + image_offset;
  const int top = (y - 1) * width;
  const int middle = y * width;
  const int bottom = (y + 1) * width;
  const int gx = -image[top + x - 1] + image[top + x + 1] -
                 2 * image[middle + x - 1] + 2 * image[middle + x + 1] -
                 image[bottom + x - 1] + image[bottom + x + 1];
  const int gy = -image[top + x - 1] - 2 * image[top + x] -
                 image[top + x + 1] + image[bottom + x - 1] +
                 2 * image[bottom + x] + image[bottom + x + 1];
  output[global_index] = static_cast<std::uint8_t>(
      min(255, abs(gx) + abs(gy)));
}

int Run(const Options& options) {
  std::vector<fs::path> input_paths;
  for (const fs::directory_entry& entry :
       fs::directory_iterator(options.input_dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".pgm") {
      input_paths.push_back(entry.path());
    }
  }
  std::sort(input_paths.begin(), input_paths.end());
  if (input_paths.empty()) {
    throw std::runtime_error("No .pgm files found in input directory");
  }

  std::vector<Image> images;
  images.reserve(input_paths.size());
  for (const fs::path& path : input_paths) {
    images.push_back(LoadPgm(path));
  }
  const int width = images.front().width;
  const int height = images.front().height;
  for (const Image& image : images) {
    if (image.width != width || image.height != height) {
      throw std::runtime_error(
          "All input images must have the same dimensions");
    }
  }

  const std::size_t pixels_per_image = static_cast<std::size_t>(width) * height;
  const std::size_t total_pixels = pixels_per_image * images.size();
  if (total_pixels >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("Batch is too large for this implementation");
  }
  std::vector<std::uint8_t> host_input(total_pixels);
  std::vector<std::uint8_t> host_output(total_pixels);
  for (std::size_t image_index = 0; image_index < images.size();
       ++image_index) {
    std::copy(images[image_index].pixels.begin(),
              images[image_index].pixels.end(),
              host_input.begin() + image_index * pixels_per_image);
  }

  CUDA_CHECK(cudaSetDevice(options.device));
  cudaDeviceProp device_properties{};
  CUDA_CHECK(cudaGetDeviceProperties(&device_properties, options.device));
  std::uint8_t* device_input = nullptr;
  std::uint8_t* device_output = nullptr;
  const std::size_t buffer_size = total_pixels * sizeof(std::uint8_t);
  CUDA_CHECK(cudaMalloc(&device_input, buffer_size));
  CUDA_CHECK(cudaMalloc(&device_output, buffer_size));

  try {
    CUDA_CHECK(cudaMemcpy(device_input, host_input.data(), buffer_size,
                          cudaMemcpyHostToDevice));
    cudaEvent_t start_event;
    cudaEvent_t stop_event;
    CUDA_CHECK(cudaEventCreate(&start_event));
    CUDA_CHECK(cudaEventCreate(&stop_event));
    const int total_pixels_int = static_cast<int>(total_pixels);
    const int pixels_per_image_int = static_cast<int>(pixels_per_image);
    const int grid_size = (total_pixels_int + kBlockSize - 1) / kBlockSize;

    CUDA_CHECK(cudaEventRecord(start_event));
    SobelBatchKernel<<<grid_size, kBlockSize>>>(
        device_input, device_output, width, height, pixels_per_image_int,
        total_pixels_int);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop_event));
    CUDA_CHECK(cudaEventSynchronize(stop_event));
    float kernel_milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_milliseconds, start_event,
                                    stop_event));
    CUDA_CHECK(cudaMemcpy(host_output.data(), device_output, buffer_size,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventDestroy(start_event));
    CUDA_CHECK(cudaEventDestroy(stop_event));

    fs::create_directories(options.output_dir);
    for (std::size_t image_index = 0; image_index < images.size();
         ++image_index) {
      const std::string output_name = images[image_index].path.stem().string() +
                                      "_sobel.pgm";
      SavePgm(options.output_dir / output_name,
              host_output.data() + image_index * pixels_per_image, width,
              height);
    }

    const double megapixels = static_cast<double>(total_pixels) / 1.0e6;
    const double throughput = kernel_milliseconds > 0.0f
                                  ? megapixels / (kernel_milliseconds / 1000.0)
                                  : 0.0;
    std::cout << std::fixed << std::setprecision(3)
              << "GPU: " << device_properties.name << " (device "
              << options.device << ")\n"
              << "Batch: " << images.size() << " images, " << width << 'x'
              << height << " each, " << total_pixels << " pixels total\n"
              << "CUDA kernel: " << kernel_milliseconds << " ms, "
              << throughput << " megapixels/s\n"
              << "Output: " << options.output_dir.string() << "\n";
  } catch (...) {
    cudaFree(device_input);
    cudaFree(device_output);
    throw;
  }

  CUDA_CHECK(cudaFree(device_input));
  CUDA_CHECK(cudaFree(device_output));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(ParseArguments(argc, argv));
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
