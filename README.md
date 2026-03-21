# MineTrack

## Repository Structure

Our project repository contains 33 directories, 54 files. Below is the ASCII tree of our repo's file structure:

```
.
├── data_collection_mod
│   ├── images
│   │   ├── accessibility.png
│   │   ├── gradle.png
│   │   ├── options.png
│   │   ├── recording_with_mobs_present.png
│   │   └── recording_without_mobs_present.png
│   ├── mods
│   │   └── fabric
│   │       └── vision-data-collector
│   │           ├── build.gradle
│   │           ├── gradle
│   │           │   └── wrapper
│   │           │       ├── gradle-wrapper.jar
│   │           │       └── gradle-wrapper.properties
│   │           ├── gradle.properties
│   │           ├── gradlew
│   │           ├── gradlew.bat
│   │           ├── LICENSE
│   │           ├── settings.gradle
│   │           └── src
│   │               ├── client
│   │               │   ├── java
│   │               │   │   └── com
│   │               │   │       └── shadexr
│   │               │   │           └── visiondatacollector
│   │               │   │               ├── AsyncVideoWriter.java
│   │               │   │               ├── mixin
│   │               │   │               │   └── client
│   │               │   │               │       └── MixinGameRenderer.java
│   │               │   │               ├── ModConfig.java
│   │               │   │               ├── PBORecorder.java
│   │               │   │               ├── PoseLogger.java
│   │               │   │               ├── RecordingManager.java
│   │               │   │               └── VisionDataCollectorClient.java
│   │               │   └── resources
│   │               │       └── vision-data-collector.client.mixins.json
│   │               └── main
│   │                   ├── java
│   │                   │   └── com
│   │                   │       └── shadexr
│   │                   │           └── visiondatacollector
│   │                   │               ├── mixin
│   │                   │               │   └── ExampleMixin.java
│   │                   │               └── VisionDataCollector.java
│   │                   └── resources
│   │                       ├── assets
│   │                       │   └── vision-data-collector
│   │                       │       └── icon.png
│   │                       ├── fabric.mod.json
│   │                       └── vision-data-collector.mixins.json
│   └── tutorial.md
├── data_visualization
│   └── path-visualizer.py
├── models
│   ├── autoencoder_dual
│   │   └── autoencoder_dual.py
│   ├── autoencoder_standard
│   │   └── autoencoder.py
│   ├── dataset_utilities
│   │   ├── decompress_video.py
│   │   ├── extracted_frames_dataset.py
│   │   ├── fix_transforms.py
│   │   ├── frame_dataset.py
│   │   ├── frame_sequence_transform_dataset.py
│   │   ├── frame_transform_dataset.py
│   │   ├── run_dataset_video.py
│   │   ├── short_seq_transform_dataset.py
│   │   └── test_transform_dataset.py
│   ├── demo_autoencoder.py
│   ├── demo_dual_autoencoder.py
│   ├── demo_encoder_mlp.py
│   ├── encoder_mlp
│   │   └── encoder_mlp.py
│   ├── notebook_helpers.py
│   ├── sequential_loss.py
│   ├── train_autoencoder.py
│   ├── train_dual_autoencoder.py
│   ├── train_encoder_mlp.py
│   ├── training_workflow.ipynb
│   └── utils.py
├── notes.md
├── README.md
└── TODO.md
```



## Root Directory
`/data_collection_mod/`: Contains the Minecraft Fabric mod used to record video and pose data.

`/data_visualization/`: Tools for plotting and visualizing collected path/movement data. 

`/models/`: Deep learning architectures, training scripts, and dataset utlity scripts for processing sequential image data. 

`/README.md`: The main project overview and landing page. 

`/notes.md`: Notes on project-specific instructions/observations.


## Data Collection Mod 
`/data_collection_mod/mods/fabric/vision-data-collector/src/client/java/.../visiondatacollector/`: The root of the Fabric mod project. 

`../AsyncVideoWriter.java`: Handles non-blocking video frame writing to disk. It takes raw image data, pipes it into FFmpeg, and saves it to disk as a series of lossless PNG images.

`../mixin/client/MixinGameRenderer.java`: Injects code into the game engine to capture frames during the rendering process. 

`../ModConfig.java`: Manages user-defined settings from `vision_collector.properties` for data collection (e.g., resolution, color/depth recording). 

`../PBORecorder.java`: Uses Pixel Buffer Objects for high-performance frame capture. 

`../PoseLogger.java`: Records player pose and gameplay metadata into `.JSONL` file. 

`../RecordingManager.java`: Coordinates all of the above scripts for data recording sessions. 

`../VisionDataCollectorClient.java`: User-interface and event-controller for the mod.


## Data Visualization
`/data_visualization/path-visualizer.py`: Generates ground truth path maps of topdown trajectory and elevation profile from logged movement data.


## Models
`/models/autoencoder_dual/autoencoder_dual.py`: Dual-head autoencoder -- learns shared latent represention from two sequential image frames, and reconstructs 1. the first image and 2. the difference between the two images.

`/models/autoencoder_standard/autoencoder.py`: Basic CNN-based autoencoder -- learns compressed feature vector from single image frame from gameplay capture and attempts to reconstruct said image from its feature vector.

`/models/encoder_mlp/encoder_mlp.py`: CNN with MLP regression head designed for estimating coordinate transforms between image frames. Currently integrated with dual autoencoder.

`/models/sequential_loss.py`: Custom loss function that computes the cumulative trajectory error over a sequence of predicted relative transforms.

`/models/train_autoencoder.py`: Script for training the standard autoencoder separate from regression models. Currently defunct.

`/models/train_dual_autoencoder.py`: Script for training the dual autoencoder separate from regression models. Currently defunct.

`/models/train_encoder_mlp.py`: Script for training the dual autoencoder and CNN-based MLP regressor pipeline.

`/models/utils.py`: Utility functions used in training scripts for accomplishing two tasks: 1. Handles geometric utilities such as converting model output to SE(3) representation and calculating geodesic loss; 2. Manages how the model learns over time by scheduling increasing sequence length milestones.


### Dataset Utilities
`/models/dataset_utilities/`: Utility scripts for image frame extraction and dataset preparation.

`../decompress_video.py`: Extract image frames from video files for training.

`../frame_dataset.py`: Custom PyTorch `Dataset` class that handles index mapping for image frames from multiple gameplay capture videos in the same directory. Used with standard autoencoder.

`../frame_sequence_transform_dataset.py`: Custom PyTorch `Dataset` class for loading images along with their corresponding 3d camera poses (i.e. coordinate transforms). Used with standard autoencoder.

`../frame_transform_dataset.py`: Custom PyTorch `Dataset` class for loading pairs of images with the relative transform between them. Used with the dual autoencoder.

`../short_seq_transform_dataset.py`: Custom PyTorch `Dataset` class for loading sequences of image frames with randomized temporal spacing along with the relative transforms between frames. Used with the dual autoencoder.


### Jupyter Notebook
`/models/training_workflow.ipynb`: Comprehensive notebook for executing and documenting the modeling pipeline.

`/models/notebook_helpers.py`: Various helper functions to be used within the Jupyter notebook. 