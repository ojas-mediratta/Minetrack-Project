package com.shadexr.visiondatacollector;

import net.fabricmc.loader.api.FabricLoader;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;

public class ModConfig {
    private static final Logger LOGGER = LoggerFactory.getLogger(ModConfig.class);
    private static int TARGET_WIDTH = 256;
    private static int TARGET_HEIGHT = 256;
    private static boolean CAPTURE_COLOR = true;
    private static boolean CAPTURE_DEPTH = true;
    private static boolean CAPTURE_POSE = true;


    private static final Path CONFIG_PATH = FabricLoader.getInstance().getConfigDir().resolve("vision_collector.properties");

    public static void load() {
        Properties props = new Properties();
        if (Files.exists(CONFIG_PATH)) {
            try (InputStream is = Files.newInputStream(CONFIG_PATH)) {
                props.load(is);
                LOGGER.debug("Loaded config file: {}", CONFIG_PATH.toString());
            } catch (IOException e) {
                LOGGER.error("Failed to load config file {}", CONFIG_PATH);
                e.printStackTrace((PrintStream) LOGGER);
            }
        } else {
            LOGGER.info("Config file does not exist");
        }

        // Parse with defaults
        TARGET_WIDTH = parseInt(props.getProperty("width"), 256);
        TARGET_HEIGHT = parseInt(props.getProperty("height"), 256);
        CAPTURE_COLOR = parseInt(props.getProperty("capture_color"), 1) != 0;
        CAPTURE_DEPTH = parseInt(props.getProperty("capture_depth"), 1) != 0;
        CAPTURE_POSE = parseInt(props.getProperty("capture_pose"), 1) != 0;

        save(); // Re-save to ensure file exists with current values
    }

    public static void save() {
        Properties props = new Properties();
        props.setProperty("width", String.valueOf(TARGET_WIDTH));
        props.setProperty("height", String.valueOf(TARGET_HEIGHT));
        props.setProperty("capture_color", String.valueOf((CAPTURE_COLOR ? 1 : 0)));
        props.setProperty("capture_depth", String.valueOf((CAPTURE_DEPTH ? 1 : 0)));
        props.setProperty("capture_pose", String.valueOf((CAPTURE_POSE ? 1 : 0)));

        try (OutputStream os = Files.newOutputStream(CONFIG_PATH)) {
            props.store(os, "Vision Data Collector Config");
        } catch (IOException e) { e.printStackTrace(); }
    }

    private static int parseInt(String s, int def) {
        try { return Integer.parseInt(s); } catch (Exception e) { return def; }
    }

    public static int getTargetWidth() {
        return TARGET_WIDTH;
    }

    public static int getTargetHeight() {
        return TARGET_HEIGHT;
    }

    public static boolean isCaptureColor() {
        return CAPTURE_COLOR;
    }

    public static boolean isCaptureDepth() {
        return CAPTURE_DEPTH;
    }

    public static boolean isCapturePose() {
        return CAPTURE_POSE;
    }
}