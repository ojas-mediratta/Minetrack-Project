package com.shadexr.visiondatacollector;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintStream;
import java.nio.ByteBuffer;
import java.nio.channels.Channels;
import java.nio.channels.WritableByteChannel;

public class AsyncVideoWriter {
    private static final Logger LOGGER = LoggerFactory.getLogger(AsyncVideoWriter.class);
    private int width;
    private int height;

    // small buffer to absorb frames
//    private BlockingQueue<ByteBuffer> frameQueue = new LinkedBlockingQueue<>(120);
    private Process ffmpegProcess;
    private OutputStream ffmpegInput;
    private WritableByteChannel outputChannel;
    private boolean isRecording = false;

    public AsyncVideoWriter() {
    }

    /**
     * Starts recording frame stream to FFMPEG
     * @param width width of image
     * @param height height of image
     * @param outputDirectory directory of output file
     * @param outputName name of output file, without extension. e.g. video for video.mp4
     * @return 0 if successfully started, -1 if error
     */
    public int startRecording(int width, int height, String outputDirectory, String outputName) {
        this.width = width;
        this.height = height;
        try {
            String[] cmd = {
                    "ffmpeg",
                    "-y",                         // Overwrite output file if it exists
                    "-f", "rawvideo",             // Input is raw binary data
                    "-pixel_format", "bgra",      // CRITICAL: Matches GL_BGRA (4 bytes: Blue, Green, Red, Alpha)
                    "-video_size", width + "x" + height,     // Must match your ModConfig target resolution
                    "-framerate", "60",           // Metadata framerate (doesn't affect encoding speed)
                    "-i", "pipe:0",               // Read from Standard Input (Java Process OutputStream)
                    "-fps_mode", "passthrough",   // CRITICAL: Do not drop/dup frames. 1 Input byte block = 1 Output Frame.
                    "-c:v", "libx264rgb",         // Use RGB mode x264 (prevents color-shift to YUV)
                    "-preset", "ultrafast",       // CPU Optimization: Trade file size for speed (prevent lag)
                    "-qp", "0",                   // Quality: 0 = Mathematically Lossless
                    new File(outputDirectory, outputName + ".mp4").getAbsolutePath()
            };
            ProcessBuilder pb = new ProcessBuilder(cmd);
            pb.redirectOutput(ProcessBuilder.Redirect.DISCARD);
            pb.redirectError(ProcessBuilder.Redirect.DISCARD);
            ffmpegProcess = pb.start();
            ffmpegInput = ffmpegProcess.getOutputStream();
            outputChannel = Channels.newChannel(ffmpegInput);
            isRecording = true;

            // TODO: make this actually asynchronous with separate thread(s) for copying and sending data to FFMPEG
        } catch (IOException e) {
            LOGGER.error("Failed to start recording. Stack trace below:");
            e.printStackTrace((PrintStream) LOGGER);
            return -1;
        }
        return 0;
    }

    /**
     * Takes in ByteBuffer frame (pointer)
     * internally makes copy and sends to FFMPEG.
     * Expects to be able to own buffer (not going to be de-linked in the background,
     * so a deep copy should be passed in
     * @param fb frame to process
     */
    public void ingestFrame(ByteBuffer fb) {
        if (!isRecording) {
            LOGGER.error("ingestFrame called when not recording");
        }
        if (fb == null) {
            LOGGER.error("attempted to capture null frame");
            return;
        }
        try
        {
            outputChannel.write(fb);
        } catch (IOException e) {
            LOGGER.error("Failed to ingest frame. Stack trace below:");
            e.printStackTrace((PrintStream) LOGGER);
        }
    }

    public void stopRecording() {
        if (!isRecording) return;
        isRecording = false;
        try {
            ffmpegInput.close();
            ffmpegProcess.waitFor();
        } catch (IOException e) {
            LOGGER.error("Failed to stop recording. Stack trace below:");
            e.printStackTrace((PrintStream) LOGGER);
        } catch (InterruptedException e) {
            LOGGER.error("Interrupted while stopping recording. Stack trace below:");
            e.printStackTrace((PrintStream) LOGGER);
        }
    }
}
