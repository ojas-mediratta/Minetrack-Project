package com.shadexr.visiondatacollector.mixin.client;

import com.mojang.blaze3d.buffers.GpuBufferSlice;
import com.mojang.blaze3d.resource.GraphicsResourceAllocator;
import com.shadexr.visiondatacollector.RecordingManager;
import net.minecraft.client.Camera;
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.LevelRenderer;
import org.joml.Matrix4f;
import org.joml.Vector4f;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
@Mixin(LevelRenderer.class)
public class MixinGameRenderer {

    @Inject(method = "renderLevel", at = @At(value = "RETURN"))
    private void onRenderLevelReturn(GraphicsResourceAllocator graphicsResourceAllocator, DeltaTracker deltaTracker,
                                     boolean bl, Camera camera, Matrix4f matrix4f, Matrix4f matrix4f2, Matrix4f matrix4f3,
                                     GpuBufferSlice gpuBufferSlice, Vector4f vector4f, boolean bl2, CallbackInfo ci) {
        // This runs EXACTLY once per frame, right after the world is drawn.
        // get Minecraft instance
        Minecraft mc = Minecraft.getInstance();

        // 2. Safety Check: If player is null, we are in the menu or loading.
        if (mc.player == null) {
            return;
        }
        // 3. Get the "Partial Tick" (0.0 to 1.0)
        // This represents how far we are between two physics ticks.
        float partialTicks = deltaTracker.getGameTimeDeltaPartialTick(false);
        RecordingManager recordingManager = RecordingManager.getInstance();
        // now call log frame if recording
        if (recordingManager.isRecording()) {
            recordingManager.logFrame(mc, partialTicks, matrix4f3);
        }
    }
}