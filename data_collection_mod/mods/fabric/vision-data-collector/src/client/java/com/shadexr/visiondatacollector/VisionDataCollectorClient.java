package com.shadexr.visiondatacollector;

import net.minecraft.client.Minecraft;
import com.mojang.blaze3d.platform.InputConstants;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keybinding.v1.KeyBindingHelper;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.fabricmc.fabric.api.client.rendering.v1.hud.HudElementRegistry;
import net.fabricmc.fabric.api.client.rendering.v1.hud.VanillaHudElements;
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;
import org.lwjgl.glfw.GLFW;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class VisionDataCollectorClient implements ClientModInitializer {
	private static final Logger log = LoggerFactory.getLogger(VisionDataCollectorClient.class);
	private static KeyMapping keyBinding;


	@Override
	public void onInitializeClient() {
		// read config
		ModConfig.load();

		// register HUD renderer
		HudElementRegistry.attachElementBefore(VanillaHudElements.CHAT, Identifier.fromNamespaceAndPath(VisionDataCollector.MOD_ID, "before_chat"), VisionDataCollectorClient::render);

		// initialize key bindings
		log.info("Initializing Vision Data Collector");
		KeyMapping.Category stopCategory = KeyMapping.Category.register(Identifier.fromNamespaceAndPath("vision-data-collector", "key_binding_stop_rec"));
		KeyMapping.Category startCategory = KeyMapping.Category.register(Identifier.fromNamespaceAndPath("vision-data-collector", "key_binding_start_rec"));

		KeyMapping startRecBinding = KeyBindingHelper.registerKeyBinding(new KeyMapping("key.vision-data-collector.key_binding_start_rec", InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_J, startCategory));
		KeyMapping stopRecBinding = KeyBindingHelper.registerKeyBinding(new KeyMapping("key.vision-data-collector.key_binding_stop_rec", InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_K, stopCategory));

		ClientTickEvents.END_CLIENT_TICK.register(client -> {
			if (client.player ==  null) {
				return;
			}
			while (startRecBinding.consumeClick()) {
				client.player.displayClientMessage(Component.literal("Starting recording"), false);
				int startStatus = RecordingManager.getInstance().startRecording();
				if (startStatus == -1) {
					client.player.displayClientMessage(Component.literal("Could not start recording"), false);
				}
				if  (startStatus == -2) {
					client.player.displayClientMessage(Component.literal("Recording is already in progress"), false);
				}
			}
			while (stopRecBinding.consumeClick()) {
				client.player.displayClientMessage(Component.literal("Stopping recording"), false);
				RecordingManager.getInstance().stopRecording();
			}
		});

		// initialize logger emergency exit on quit
		ClientPlayConnectionEvents.DISCONNECT.register((handler, client) -> {
			if (RecordingManager.getInstance().isRecording()) {
				log.info("Level exited while still recording, stopping recording");
				RecordingManager.getInstance().stopRecording();
			}
		});
	}

	private static void render(GuiGraphics graphics, DeltaTracker tickCounter) {
		int red = 0xFFFF0000;
		if (RecordingManager.getInstance().isRecording()) {
			if (RecordingManager.getInstance().mobsPresent()) {
				graphics.drawString(Minecraft.getInstance().font, "recording with mobs present...", 0, 0, red, false);
			}
			else {
				graphics.drawString(Minecraft.getInstance().font, "recording without mobs present...", 0, 0, red, false);
			}
		}
	}
}