import cv2
import glob

frame_paths = sorted(glob.glob("../../data/test_data_nether/*/color*.png"))
for frame_path in frame_paths:
    img_bgr = cv2.imread(frame_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    combined_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR) # convert back to BGR for display
    cv2.imshow("Extracted Frame", combined_img)
    k = cv2.waitKey(10)  # Wait for a key press to move to the next frame
    if k == 27:  # Press 'Esc' to exit early
        break

cv2.destroyAllWindows()