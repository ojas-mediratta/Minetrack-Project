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

## Core
/README.md: Project structure and file map.
/.gitignore: Git ignore rules for datasets, caches, and artifacts.
/requirements.txt: Python dependencies for modeling and utilities.
/notes.md: Working notes and project context.
/TODO.md: Task backlog and next work items.

## Data Collection
/data_collection_mod/: Minecraft data-capture subsystem and setup docs.
/data_collection_mod/tutorial.md: Setup and usage guide for running the collector mod.
/data_collection_mod/images/: Reference screenshots used in setup instructions.
/data_collection_mod/mods/: Mod-loader specific implementations.
/data_collection_mod/mods/fabric/: Fabric workspace for the collector.
/data_collection_mod/mods/fabric/vision-data-collector/: Main Fabric mod project.
/data_collection_mod/mods/fabric/vision-data-collector/src/: Mod source code.
/data_collection_mod/mods/fabric/vision-data-collector/src/client/java/com/shadexr/visiondatacollector/AsyncVideoWriter.java: Asynchronous frame writer pipeline.
/data_collection_mod/mods/fabric/vision-data-collector/src/client/java/com/shadexr/visiondatacollector/ModConfig.java: Runtime configuration loader.
/data_collection_mod/mods/fabric/vision-data-collector/src/client/java/com/shadexr/visiondatacollector/PBORecorder.java: GPU-backed frame capture implementation.
/data_collection_mod/mods/fabric/vision-data-collector/src/client/java/com/shadexr/visiondatacollector/PoseLogger.java: Player/camera pose logger.
/data_collection_mod/mods/fabric/vision-data-collector/src/client/java/com/shadexr/visiondatacollector/RecordingManager.java: Recording session coordinator.
/data_collection_mod/mods/fabric/vision-data-collector/src/client/java/com/shadexr/visiondatacollector/VisionDataCollectorClient.java: Client mod entrypoint and hooks.
/data_collection_mod/mods/fabric/vision-data-collector/src/client/java/com/shadexr/visiondatacollector/mixin/client/MixinGameRenderer.java: Render pipeline injection for capture timing.
/data_collection_mod/mods/fabric/vision-data-collector/src/main/resources/fabric.mod.json: Fabric mod metadata.

## Data and Visualization
/data/: Output datasets and generated experiment artifacts.
/data_visualization/: Utilities for visualizing recorded trajectories.
/data_visualization/path-visualizer.py: Path plotting script for movement logs.

## Models
/models/: ML architectures, dataset adapters, training scripts, and demos.
/models/autoencoder_standard/: Single-frame autoencoder model.
/models/autoencoder_standard/autoencoder.py: Standard autoencoder definition.
/models/autoencoder_dual/: Dual-frame autoencoder model.
/models/autoencoder_dual/autoencoder_dual.py: Dual autoencoder definition.
/models/encoder_mlp/: CNN encoder + MLP regression model.
/models/encoder_mlp/encoder_mlp.py: Encoder-MLP model definition.
/models/encoder_lstm/: Sequence model for temporal regression.
/models/encoder_lstm/encoder_lstm.py: Encoder-LSTM model definition.
/models/dataset_utilities/: Dataset preprocessing and loading helpers.
/models/dataset_utilities/decompress_video.py: Video-to-frame extraction utility.
/models/dataset_utilities/frame_dataset.py: Base frame dataset class.
/models/dataset_utilities/frame_transform_dataset.py: Paired-frame transform dataset class.
/models/dataset_utilities/frame_sequence_transform_dataset.py: Sequence transform dataset class.
/models/dataset_utilities/short_seq_transform_dataset.py: Short-window sequence dataset.
/models/train_autoencoder.py: Training entrypoint for standard autoencoder.
/models/train_dual_autoencoder.py: Training entrypoint for dual autoencoder.
/models/train_encoder_mlp.py: Training entrypoint for encoder-MLP.
/models/train_encoder_lstm.py: Training entrypoint for encoder-LSTM.
/models/demo_autoencoder.py: Inference/demo runner for standard autoencoder.
/models/demo_dual_autoencoder.py: Inference/demo runner for dual autoencoder.
/models/demo_encoder_mlp.py: Inference/demo runner for encoder-MLP.
/models/demo_encoder_lstm.py: Inference/demo runner for encoder-LSTM.
/models/training/: Shared modular training framework.
/models/training/runner.py: Central training orchestration.
/models/training/losses.py: Training loss implementations.
/models/training/checkpoints.py: Checkpoint save/load utilities.
/models/metrics.py: Evaluation metric helpers.
/models/sequential_loss.py: Sequence-level trajectory loss functions.
/models/utils.py: Shared modeling/training utility helpers.
/models/notebook_helpers.py: Helper functions for notebook workflows.
/models/training_workflow.ipynb: End-to-end experimentation notebook.
