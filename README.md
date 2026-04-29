# MineTrack Repository Structure

## Repository Structure
```text
.
├── data/
│   └── (dataset outputs and experiment artifacts)
├── data_collection_mod/
│   ├── tutorial.md
│   ├── images/
│   │   ├── accessibility.png
│   │   ├── gradle.png
│   │   ├── options.png
│   │   ├── recording_with_mobs_present.png
│   │   └── recording_without_mobs_present.png
│   └── mods/
│       └── fabric/
│           └── vision-data-collector/
│               ├── build.gradle
│               ├── gradle.properties
│               ├── settings.gradle
│               ├── gradlew
│               ├── gradlew.bat
│               └── src/
│                   ├── client/
│                   │   ├── java/com/shadexr/visiondatacollector/
│                   │   │   ├── AsyncVideoWriter.java
│                   │   │   ├── ModConfig.java
│                   │   │   ├── PBORecorder.java
│                   │   │   ├── PoseLogger.java
│                   │   │   ├── RecordingManager.java
│                   │   │   ├── VisionDataCollectorClient.java
│                   │   │   └── mixin/client/MixinGameRenderer.java
│                   │   └── resources/
│                   │       └── vision-data-collector.client.mixins.json
│                   └── main/
│                       ├── java/com/shadexr/visiondatacollector/
│                       │   ├── VisionDataCollector.java
│                       │   └── mixin/ExampleMixin.java
│                       └── resources/
│                           ├── fabric.mod.json
│                           ├── vision-data-collector.mixins.json
│                           └── assets/vision-data-collector/icon.png
├── data_visualization/
│   └── path-visualizer.py
├── models/
│   ├── autoencoder_standard/
│   │   └── autoencoder.py
│   ├── autoencoder_dual/
│   │   └── autoencoder_dual.py
│   ├── encoder_mlp/
│   │   └── encoder_mlp.py
│   ├── encoder_lstm/
│   │   └── encoder_lstm.py
│   ├── dataset_utilities/
│   │   ├── decompress_video.py
│   │   ├── extracted_frames_dataset.py
│   │   ├── fix_transforms.py
│   │   ├── frame_dataset.py
│   │   ├── frame_sequence_transform_dataset.py
│   │   ├── frame_transform_dataset.py
│   │   ├── run_dataset_video.py
│   │   ├── short_seq_transform_dataset.py
│   │   └── test_transform_dataset.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── checkpoints.py
│   │   ├── demos.py
│   │   ├── encoder_mlp_ops.py
│   │   ├── geometry_metrics.py
│   │   ├── losses.py
│   │   ├── paths.py
│   │   ├── runner.py
│   │   ├── trainer_standard_ae.py
│   │   ├── trainer_dual_ae.py
│   │   ├── trainer_mlp.py
│   │   └── trainer_lstm.py
│   ├── checkpoints_mlp/
│   │   └── plains_mlp_march_4/training_history.csv
│   ├── demo_autoencoder.py
│   ├── demo_dual_autoencoder.py
│   ├── demo_encoder_mlp.py
│   ├── demo_encoder_lstm.py
│   ├── train_autoencoder.py
│   ├── train_dual_autoencoder.py
│   ├── train_encoder_mlp.py
│   ├── train_encoder_lstm.py
│   ├── render_eval_video.py
│   ├── metrics.py
│   ├── notebook_helpers.py
│   ├── sequential_loss.py
│   ├── training_workflow.ipynb
│   └── utils.py
├── .gitignore
├── README.md
├── requirements.txt
├── notes.md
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

### Core Model Architectures
`/models/autoencoder_standard/autoencoder.py`: Basic CNN-based autoencoder -- learns compressed feature vector from single image frame from gameplay capture and attempts to reconstruct said image from its feature vector.

`/models/autoencoder_dual/autoencoder_dual.py`: Dual-head autoencoder -- learns shared latent representation from two sequential image frames, and reconstructs 1. the first image and 2. the difference between the two images.

`/models/encoder_mlp/encoder_mlp.py`: CNN with MLP regression head designed for estimating coordinate transforms between image frames. Currently integrated with dual autoencoder.

`/models/encoder_lstm/encoder_lstm.py`: LSTM-based encoder that processes sequences of image frames using the dual autoencoder's feature encoder and applies an LSTM layer to capture temporal dependencies for improved transform prediction.

`/models/encoder_transformer/encoder_transformer.py`: Transformer-based encoder that uses multi-head self-attention to process sequences of image frames for improved temporal modeling and transform prediction.

### Training Scripts
`/models/train_autoencoder.py`: Script for training the standard autoencoder separate from regression models. Currently defunct.

`/models/train_dual_autoencoder.py`: Script for training the dual autoencoder separate from regression models. Currently defunct.

`/models/train_encoder_mlp.py`: Script for training the dual autoencoder and CNN-based MLP regressor pipeline.

`/models/train_encoder_lstm.py`: Script for training the LSTM-based encoder model with support for variable-length sequences.

`/models/train_encoder_transformer.py`: Script for training the transformer-based encoder model with support for variable-length sequences and learning rate scheduling.

### Demonstration and Evaluation Scripts
`/models/demo_autoencoder.py`: Demonstration script that loads a trained standard autoencoder checkpoint and performs inference on sample frames for testing and visualization.

`/models/demo_dual_autoencoder.py`: Demonstration script that loads a trained dual autoencoder checkpoint and runs inference on image frame pairs.

`/models/demo_encoder_mlp.py`: Demonstration script that loads trained MLP encoder checkpoints, runs the model on consecutive frame pairs from test data, and visualizes predicted trajectories against ground truth paths.

`/models/demo_encoder_lstm.py`: Demonstration script for the LSTM encoder model; loads checkpoints, processes frame sequences, and compares predicted trajectories to ground truth.

`/models/demo_encoder_transformer.py`: Demonstration script for the transformer encoder model; loads checkpoints, processes frame sequences with self-attention mechanisms, and compares predicted trajectories to ground truth.

`/models/render_eval_video.py`: Script to generate evaluation videos that overlay predicted trajectories on gameplay footage with temporal visualization, useful for qualitative assessment of model performance.

### Utilities
`/models/metrics.py`: Evaluation utilities and trajectory analysis functions for computing model performance metrics.

`/models/sequential_loss.py`: Custom loss function that computes the cumulative trajectory error over a sequence of predicted relative transforms.

`/models/utils.py`: Utility functions used in training scripts for accomplishing two tasks: 1. Handles geometric utilities such as converting model output to SE(3) representation and calculating geodesic loss; 2. Manages how the model learns over time by scheduling increasing sequence length milestones.

`/models/notebook_helpers.py`: Various helper functions to be used within the Jupyter notebook.

### Training Infrastructure
`/models/training_workflow.ipynb`: Comprehensive notebook for executing and documenting the modeling pipeline.

`/models/checkpoints_mlp/`: Directory containing saved checkpoint files for MLP-based encoder models at various training epochs, organized by experiment (e.g., `plains_mlp_march_4/`).

`/models/checkpoints_lstm/`: Directory containing saved checkpoint files for LSTM-based encoder models at various training epochs.

`/models/checkpoints_dual/`: Directory containing saved checkpoint files for dual autoencoder models at various training epochs.

`/models/artifacts/`: Directory for storing training/evaluation artifacts such as generated visualizations and temporary output files.

`/models/metrics/`: Directory for storing computed metrics and evaluation results from model runs.

### Dataset Utilities
`/models/dataset_utilities/`: Utility scripts for image frame extraction and dataset preparation.

`../decompress_video.py`: Extract image frames from video files for training.

`../extracted_frames_dataset.py`: Custom PyTorch `Dataset` class for loading pre-extracted image frames from a directory.

`../frame_dataset.py`: Custom PyTorch `Dataset` class that handles index mapping for image frames from multiple gameplay capture videos in the same directory. Used with standard autoencoder.

`../frame_sequence_transform_dataset.py`: Custom PyTorch `Dataset` class for loading images along with their corresponding 3d camera poses (i.e. coordinate transforms). Used with standard autoencoder.

`../frame_transform_dataset.py`: Custom PyTorch `Dataset` class for loading pairs of images with the relative transform between them. Used with the dual autoencoder.

`../short_seq_transform_dataset.py`: Custom PyTorch `Dataset` class for loading sequences of image frames with randomized temporal spacing along with the relative transforms between frames. Used with the dual autoencoder and LSTM/Transformer encoders.

`../fix_transforms.py`: Utility script for correcting transform data in datasets.

`../run_dataset_video.py`: Script to generate videos from dataset frames for visualization and verification.

`../test_transform_dataset.py`: Test script for validating dataset utilities and transform operations.