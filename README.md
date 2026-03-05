# MineTrack

## Training
1. Collect training data using the mod in `data_collection_mod/`
2. Create a folder `data/[some description here]` and put collected training data folders in that folder
3. Use `models/dataset_utilities/decompress_video.py` which will create a new folder in `data` with PNGs. (you will need to modify `decompress_video.py` to look for your data folder)
4. Modify `models/dataset_utilities/extracted_frames_dataset.py` to fetch images from the extracted frame folder
5. Run `models/dataset_utilities/train_autoencoder.py`. This should create `models/checkpoints` with model checkpoints saved every 2 epochs.