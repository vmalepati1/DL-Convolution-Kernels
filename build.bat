nvcc naive_conv2d.cu -o naive_conv2d.exe
nvcc tiled_conv2d.cu -Xptxas="-v" -o tiled_conv2d.exe