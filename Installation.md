# Required Components
1. A Windows, Linux, or potentially Mac machine with CMake
2. [LibTorch (C++ Version of Pytorch)](https://pytorch.org/)
<p>&emsp;&emsp;&emsp;
    <img src="https://user-images.githubusercontent.com/70974869/192141845-f631e6c8-d01e-44b8-8af3-38109f76c645.JPG" width="500">
</p>

3. [CUDA Toolkit Matching the Libtorch Version you Chose (Optional if you are only using CPU)](https://developer.nvidia.com/cuda-toolkit-archive) 


You may select either CPU or CUDA, but CUDA is highly recommended. You must have an NVIDIA GPU in order to use CUDA.

# Setup
1. Set up all of the [required components](#Required-Components) and make sure they are all working on their own to avoid any weird bugs.
2. Clone this repo into your own folder with the following command: 
```
git clone https://github.com/AidanShipperley/PPO_LibTorch.git
```

3. Place the ```libtorch``` folder downloaded from PyTorch into the parent directory of PPO_LibTorch. Your file structure should resemble this:
```
root
├── libtorch
│   └── Libtorch Files (bin/, cmake/, etc.)...
└── PPO_LibTorch
    └── PPO_LibTorch Source Files (PPO_Discrete.h, PPO_Discrete.cpp, etc.)...
```

