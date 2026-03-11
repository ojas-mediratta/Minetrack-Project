package com.shadexr.visiondatacollector;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class PoseLogger {
    private static final Logger LOGGER = LoggerFactory.getLogger(PoseLogger.class);
    private BufferedWriter writer;
    private boolean isCapturing = false;

    // Constructor: No arguments needed now
    public PoseLogger() {
    }

    /**
     * Starts capturing pose data to the specified filename.
     * If a capture is already running, it will be stopped and saved first.
     * * @param filename The name/path of the file to create (e.g., "recording_01.jsonl")
     */
    public void startCapture(String filename) {
        // Safety: Prevent abandoning an open file handle if the user forgets to stop
        if (isCapturing) {
            LOGGER.warn("Capture already in progress! Stopping previous capture automatically.");
            stopCapture();
        }

        try {
            File file = new File(filename);

            // Create a buffered writer for high-performance I/O
            writer = new BufferedWriter(new FileWriter(file));
            isCapturing = true;
            LOGGER.info("PoseLogger started. Writing to: " + file.getAbsolutePath());

        } catch (IOException e) {
            LOGGER.error("Failed to start PoseLogger with file: " + filename, e);
            isCapturing = false;
        }
    }

    /**
     * Logs a single frame of pose data.
     *
     * @param frameIndex index of current pose
     * @param x          X position (Camera/Eye)
     * @param y          Y position (Camera/Eye)
     * @param z          Z position (Camera/Eye)
     * @param pitch      Rotation around X-axis (Looking Up/Down)
     * @param yaw        Rotation around Y-axis (Looking Left/Right)
     * @param fov        Effective Vertical Field of View
     */
    public void logPose(long frameIndex, double x, double y, double z, double pitch, double yaw, double fov, String biome, boolean isRaining, long dayTime, long mobsPresent) {
        if (!isCapturing || writer == null) {
            return;
        }

        try {
            // Manually construct JSON string for speed
            String jsonLine = String.format(
                    "{\"frame\": %d, \"x\": %.6f, \"y\": %.6f, \"z\": %.6f, \"pitch\": %.4f, \"yaw\": %.4f, \"fov\": %.4f, \"biome\": \"%s\", \"raining\": %b, \"daytime\": %d, \"mobs\": %d}",
                    frameIndex, x, y, z, pitch, yaw, fov, biome, isRaining,  dayTime, mobsPresent
            );

            writer.write(jsonLine);
            writer.newLine();

        } catch (IOException e) {
            LOGGER.error("Failed to write pose data", e);
        }
    }

    public void stopCapture() {
        if (!isCapturing) return;

        isCapturing = false;
        try {
            if (writer != null) {
                writer.flush();
                writer.close();
                writer = null;
            }
        } catch (IOException e) {
            LOGGER.error("Failed to close PoseLogger", e);
        }
    }

    public boolean isCapturing() {
        return isCapturing;
    }
}