package com.shadexr.visiondatacollector;

import net.minecraft.client.Minecraft;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import java.util.UUID;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.phys.Vec3;
import org.joml.Matrix4f;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.nio.ByteBuffer;
import java.text.SimpleDateFormat;
import java.util.Date;

public class RecordingManager {
    // make this a singleton
    private static final RecordingManager INSTANCE = new RecordingManager();
    private static final Logger LOGGER = LoggerFactory.getLogger(RecordingManager.class);

    private final PoseLogger poseLogger;
    private final AsyncVideoWriter colorVideoWriter;
    private final AsyncVideoWriter depthVideoWriter;

    // state variables
    private boolean isRecording = false;
    private long frameCount = 0; // outputs are 1-indexed but use double buffering
    private PoseData pendingPose = null;
    // Simple container for pose buffer
    record PoseData(double x, double y, double z, double pitch, double yaw, double fov, String biomeName, boolean isRaining, long dayTime, long mobsPresent) {}

    // private constructor
    private RecordingManager() {
        this.poseLogger = new PoseLogger();
        this.colorVideoWriter = new AsyncVideoWriter();
        this.depthVideoWriter = new AsyncVideoWriter();
    }

    public static RecordingManager getInstance() {
        return INSTANCE;
    }

    public boolean isRecording() {
        return isRecording;
    }

    public boolean mobsPresent() {
        return (pendingPose.mobsPresent > 0);
    }

    /**
     * Starts recording of frames and poses
     * @return 0 if success, -1 if recording could not start, -2 if recording is already started
     */
    public int startRecording() {
        if (isRecording) return -2;

        try {
            // create timestamp based folder name
            String timestamp = new SimpleDateFormat("yyyy-MM-dd_HH.mm.ss").format(new Date());
            // Get a short, random 8-character alphanumeric string
            String shortId = UUID.randomUUID().toString().substring(0, 8);
            String runName = "run_" + timestamp + "_" + shortId;

            // create directory
            File recordingDirectory = new File(runName);
            if (!recordingDirectory.mkdirs()) {
                LOGGER.error("Could not create directory: " + recordingDirectory.getAbsolutePath());
                return -1;
            }

            LOGGER.info("Starting recording: " + runName);

            // start pose logger
            if (ModConfig.isCapturePose()) {
                poseLogger.startCapture(new File(recordingDirectory, "tf_001_" + timestamp + "_" + shortId + ".jsonl").getAbsolutePath());
            }

            // start video writers
            if (ModConfig.isCaptureColor()) {
                colorVideoWriter.startRecording(ModConfig.getTargetWidth(), ModConfig.getTargetHeight(), recordingDirectory.getAbsolutePath(), "color_" + timestamp + "_" + shortId);
            }
            if (ModConfig.isCaptureDepth()) {
                depthVideoWriter.startRecording(ModConfig.getTargetWidth(), ModConfig.getTargetHeight(), recordingDirectory.getAbsolutePath(), "depth_" + timestamp + "_" + shortId);
            }

            // set state vars
            isRecording = true;
            frameCount = 0;
        } catch (Exception e) {
            LOGGER.error("Error starting recording", e);
            stopRecording();
            return -1;
        }
        return 0;
    }

    /**
     * Stops recording frames + pose and cleans up writers.
     * Note this drops the last frame + pose since double
     * buffering is used.
     */
    public void stopRecording() {
        if (!isRecording) return;

        LOGGER.info("Stopping recording. Captured " + frameCount + " frames");
        isRecording = false;

        // stop pose logger
        if (ModConfig.isCapturePose()) {
            poseLogger.stopCapture();
        }

        // stop video writer
        if (ModConfig.isCaptureColor()) {
            colorVideoWriter.stopRecording();
        }
        if (ModConfig.isCaptureDepth()) {
            depthVideoWriter.stopRecording();
        }
        pendingPose = null;
    }

    public void logFrame(Minecraft mc, float partialTicks, Matrix4f projectionMatrix) {
        if (!isRecording) return;
        if (mc.player == null) return;

        try {
            // capture video frame (BGRA pixels in ByteBuffer)
            ByteBuffer colorFrame = null;
            if (ModConfig.isCaptureColor()) {
                colorFrame = PBORecorder.captureColor(mc);
            }
            ByteBuffer depthFrame = null;
            if (ModConfig.isCaptureDepth()) {
                depthFrame = PBORecorder.captureDepth(mc);
            }

            // capture pose data
            Vec3 position = mc.player.getEyePosition(partialTicks);

            // 5. Calculate Interpolated Rotation (Yaw/Pitch)
            float yaw = Mth.lerp(partialTicks, mc.player.yRotO, mc.player.getYRot());
            float pitch = Mth.lerp(partialTicks, mc.player.xRotO, mc.player.getXRot());

            // get FOV
            double fov = 2.0 * Math.atan(1.0 / projectionMatrix.m11()); // Returns radians

            // get biome + weather + time + mobs present
            String biomeName = "";
            boolean isRaining = false;
            long dayTime = -1;
            long mobsPresent = -1;
            BlockPos pos = new BlockPos(mc.player.blockPosition());
            if (mc.level != null) {
                Holder<Biome> biomeEntry = mc.level.getBiome(pos);
                biomeName = biomeEntry.getRegisteredName();
                isRaining = mc.level.isRaining();
                dayTime = mc.level.getDayTime() % 24000;
                Iterable<Entity> entityIterable = mc.level.entitiesForRendering();
                // find if any mobs present
                mobsPresent++;
                for (Entity entity : entityIterable) {
                    if (entity instanceof Mob mob) {
                        if (mc.level.getGameTime() % 20 == 0) {
                            LOGGER.info(mob.toString());
                        }
                        mobsPresent++;
                    }
                }
            }

            // create pose information for current frame
            PoseData currentPose = new PoseData(position.x, position.y, position.z, pitch, yaw, fov, biomeName, isRaining, dayTime, mobsPresent);

            // we don't want to log the first frame since the video frame will be blank (from double buffering)
            if (pendingPose != null) {
                // log previous pose
                if (ModConfig.isCapturePose()) {
                    poseLogger.logPose(
                            this.frameCount, pendingPose.x, pendingPose.y, pendingPose.z,
                            pendingPose.pitch, pendingPose.yaw, pendingPose.fov, pendingPose.biomeName, pendingPose.isRaining, pendingPose.dayTime, pendingPose.mobsPresent);
                }

                // write frame (previous since it came from double buffer
                if (ModConfig.isCaptureColor()) {
                    colorVideoWriter.ingestFrame(colorFrame);
                }
                if (ModConfig.isCaptureDepth()) {
                    depthVideoWriter.ingestFrame(depthFrame);
                }
            }
            pendingPose = currentPose;
            frameCount++;
        } catch (Exception e) {
            LOGGER.error("Error logging frame", e);
            stopRecording();
        }
    }
}
