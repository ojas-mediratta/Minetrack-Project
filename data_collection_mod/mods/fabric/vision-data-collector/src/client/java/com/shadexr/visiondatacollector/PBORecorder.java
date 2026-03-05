package com.shadexr.visiondatacollector;

import com.mojang.blaze3d.opengl.DirectStateAccess;
import com.mojang.blaze3d.opengl.GlDevice;
import com.mojang.blaze3d.opengl.GlStateManager;
import com.mojang.blaze3d.opengl.GlTexture;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.systems.RenderSystem;
import net.minecraft.client.Minecraft;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL15;
import org.lwjgl.opengl.GL21;
import org.lwjgl.opengl.GL30;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.ByteBuffer;

public class PBORecorder {
    // color buffers
    private static final int[] pboIds = new int[2]; // Double buffer (Ping-Pong)
    private static int scaledFboId = -1;
    private static int index = 0;
    private static int nextIndex = 1;
    // depth buffers
    private static final int[] pboDepthIds = new int[2]; // Double buffer (Ping-Pong) for depth buffer
    private static int scaledDepthFboId = -1;
    private static int wrapperDepthFboId = -1;
    private static int depthIndex = 0;
    private static int depthNextIndex = 1;
    // state
    private static boolean init = false;
    private static int outputWidth = 256;
    private static int outputHeight = 256;
    private static final Logger log = LoggerFactory.getLogger(PBORecorder.class);

    public static void init(int w, int h) {
        // set outputWidth and outputHeight according to config file
        outputWidth = ModConfig.getTargetWidth();
        outputHeight = ModConfig.getTargetHeight();
        // Calculate size: Width * Height * 4 bytes for BGRA
        // Minecraft Framebuffer is usually BGRA (4 bytes)
        long scaledBufferSize = (long) outputWidth * outputHeight * 4;

        if (ModConfig.isCaptureColor()) {
            // Generate 2 Buffers for PBO double buffering
            pboIds[0] = GL15.glGenBuffers();
            pboIds[1] = GL15.glGenBuffers();
            scaledFboId = GlStateManager.glGenFramebuffers();
            int scaledTexId = GlStateManager._genTexture();
            // setup texture
            GlStateManager._bindTexture(scaledTexId);
            GlStateManager._texImage2D(GL11.GL_TEXTURE_2D, 0, GL11.GL_RGB, outputWidth, outputHeight, 0, GL11.GL_RGB, GL11.GL_UNSIGNED_BYTE, null);
            GlStateManager._texParameter(GL11.GL_TEXTURE_2D, GL11.GL_TEXTURE_MIN_FILTER, GL11.GL_LINEAR);
            GlStateManager._texParameter(GL11.GL_TEXTURE_2D, GL11.GL_TEXTURE_MAG_FILTER, GL11.GL_LINEAR);

            // Attach texture to FBO
            GlStateManager._glBindFramebuffer(GL30.GL_FRAMEBUFFER, scaledFboId);
            GlStateManager._glFramebufferTexture2D(GL30.GL_FRAMEBUFFER, GL30.GL_COLOR_ATTACHMENT0, GL11.GL_TEXTURE_2D, scaledTexId, 0);

            // 2. Allocate memory for them on the GPU/Driver side
            for (int id : pboIds) {
                GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, id);
                // GL_STREAM_READ = We write once (from GPU), read sometimes (from CPU)
                GL15.glBufferData(GL21.GL_PIXEL_PACK_BUFFER, scaledBufferSize, GL15.GL_STREAM_READ);
            }

            GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, 0); // Unbind
        }

        // optionally create depth FBOs
        if (ModConfig.isCaptureDepth()) {
            // generates buffers
            pboDepthIds[0] = GL30.glGenBuffers();
            pboDepthIds[1] = GL30.glGenBuffers();
            scaledDepthFboId = GlStateManager.glGenFramebuffers();
            int scaledDepthTexId = GlStateManager._genTexture();
            // setup texture
            GlStateManager._bindTexture(scaledDepthTexId);
            GlStateManager._texImage2D(GL11.GL_TEXTURE_2D, 0, GL11.GL_DEPTH_COMPONENT, outputWidth, outputHeight, 0, GL11.GL_DEPTH_COMPONENT, GL11.GL_UNSIGNED_SHORT, null);
            GlStateManager._texParameter(GL11.GL_TEXTURE_2D, GL11.GL_TEXTURE_MIN_FILTER, GL11.GL_NEAREST);
            GlStateManager._texParameter(GL11.GL_TEXTURE_2D, GL11.GL_TEXTURE_MAG_FILTER, GL11.GL_NEAREST);

            // Attach texture to FBO
            GlStateManager._glBindFramebuffer(GL30.GL_FRAMEBUFFER, scaledDepthFboId);
            GlStateManager._glFramebufferTexture2D(GL30.GL_FRAMEBUFFER, GL30.GL_DEPTH_ATTACHMENT, GL11.GL_TEXTURE_2D, scaledDepthTexId, 0);
            // disable color read / write for depth texture
            GL11.glDrawBuffer(GL11.GL_NONE);
            GL11.glReadBuffer(GL11.GL_NONE);

            GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, 0);

            // Allocate memory for them on the GPU/Driver side
            for (int id : pboDepthIds) {
                GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, id);
                // GL_STREAM_READ = We write once (from GPU), read sometimes (from CPU)
                GL15.glBufferData(GL21.GL_PIXEL_PACK_BUFFER, scaledBufferSize, GL15.GL_STREAM_READ);
            }

            GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, 0); // Unbind
            wrapperDepthFboId = GlStateManager.glGenFramebuffers();
        }

        init = true;
    }
    public static ByteBuffer captureColor(Minecraft mc) {
        if (!ModConfig.isCaptureColor()) {
            return null;
        }
        RenderTarget rt = mc.getMainRenderTarget();
        if (!init) {
            init(rt.width, rt.height);
        }
        // We want to maintain aspect ratio of Target, not Screen.
        double gameAspect = (double) rt.width / rt.height;
        double targetAspect = (double) outputWidth / outputHeight;

        int srcX = 0, srcY = 0, srcW = rt.width, srcH = rt.height;

        if (gameAspect > targetAspect) {
            // Screen is too wide; crop sides
            int newW = (int) (rt.height * targetAspect);
            srcX = (rt.width - newW) / 2;
            srcW = newW;
        } else {
            // Screen is too tall; crop top/bottom
            int newH = (int) (rt.width / targetAspect);
            srcY = (rt.height - newH) / 2;
            srcH = newH;
        }
        // Get color framebuffer as read target
        GlDevice device = (GlDevice)RenderSystem.getDevice();
        DirectStateAccess directStateAccess = device.directStateAccess();
        GlTexture colorTexture = (GlTexture)rt.getColorTexture();
        int colorTextureFBO = colorTexture.getFbo(directStateAccess, null);
        GlStateManager._glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, colorTextureFBO);
        // 4. Bind our Scaler FBO as the DRAW target
        GlStateManager._glBindFramebuffer(GL30.GL_DRAW_FRAMEBUFFER, scaledFboId);

        // Blit from screen frame buffer to scaled FBO
        GlStateManager._glBlitFrameBuffer(
                srcX, srcY, srcX + srcW, srcY + srcH,
                0, outputHeight, outputWidth, 0,
                GL11.GL_COLOR_BUFFER_BIT, GL11.GL_LINEAR
        );
        // 7. Proceed to PBO Read (Reading from scaledFboId)
        GlStateManager._glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, scaledFboId);

        // --- Step 1: Request Transfer for CURRENT Frame (Asynchronous) ---

        // Bind the "Writer" PBO
        GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, pboIds[index]);

        // Read pixels from scaled FBO -> PBO (Returns immediately-ish)
        // Note: use GL_BGRA usually, as it's faster on most GPUs, we swap in FFmpeg
        GlStateManager._readPixels(0, 0, outputWidth, outputHeight, GL30.GL_BGRA, GL11.GL_UNSIGNED_BYTE, 0);

        // --- Step 2: Read Data from PREVIOUS Frame (CPU Sync) ---

        // Bind the "Reader" PBO
        GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, pboIds[nextIndex]);

        // Map the buffer to CPU memory
        ByteBuffer buffer = GL15.glMapBuffer(GL21.GL_PIXEL_PACK_BUFFER, GL15.GL_READ_ONLY);

        ByteBuffer fbCopy;


        if (buffer != null) {
            // copy to new bytebuffer
            fbCopy = ByteBuffer.allocate(buffer.capacity());
            buffer.rewind();
            fbCopy.put(buffer);
            buffer.rewind();
            fbCopy.flip();
            // now unmap mapped buffer since we are done with it
            GL15.glUnmapBuffer(GL21.GL_PIXEL_PACK_BUFFER);
        } else {
            fbCopy = null;
        }

        // Swap indices for next frame
        GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, 0);
        index = (index + 1) % 2;
        nextIndex = (nextIndex + 1) % 2;
        return fbCopy;
    }
    public static ByteBuffer captureDepth(Minecraft mc) {
        if (!ModConfig.isCaptureDepth()) {
            return null;
        }
        RenderTarget rt = mc.getMainRenderTarget();
        if (!init) {
            init(rt.width, rt.height);
        }
        // We want to maintain aspect ratio of Target, not Screen.
        double gameAspect = (double) rt.width / rt.height;
        double targetAspect = (double) outputWidth / outputHeight;

        int srcX = 0, srcY = 0, srcW = rt.width, srcH = rt.height;

        if (gameAspect > targetAspect) {
            // Screen is too wide; crop sides
            int newW = (int) (rt.height * targetAspect);
            srcX = (rt.width - newW) / 2;
            srcW = newW;
        } else {
            // Screen is too tall; crop top/bottom
            int newH = (int) (rt.width / targetAspect);
            srcY = (rt.height - newH) / 2;
            srcH = newH;
        }
        // Get depth framebuffer as read target
        int gameDepthTexId = ((GlTexture) rt.getDepthTexture()).glId();
        GlStateManager._glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, wrapperDepthFboId);
        GlStateManager._glFramebufferTexture2D(
                GL30.GL_READ_FRAMEBUFFER,
                GL30.GL_DEPTH_ATTACHMENT,
                GL11.GL_TEXTURE_2D,
                gameDepthTexId,
                0
        );
        // 4. Bind our Scaler FBO as the DRAW target
        GlStateManager._glBindFramebuffer(GL30.GL_DRAW_FRAMEBUFFER, scaledDepthFboId);

        GlStateManager._clear(GL11.GL_DEPTH_BUFFER_BIT);

        // Blit from screen frame buffer to scaled FBO
        GlStateManager._glBlitFrameBuffer(
                srcX, srcY, srcX + srcW, srcY + srcH,
                0, outputHeight, outputWidth, 0,
                GL11.GL_DEPTH_BUFFER_BIT, GL11.GL_NEAREST
        );
        // 7. Proceed to PBO Read (Reading from scaledFboId)
        GlStateManager._glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, scaledDepthFboId);

        // --- Step 1: Request Transfer for CURRENT Frame (Asynchronous) ---

        // Bind the "Writer" PBO
        GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, pboDepthIds[depthIndex]);

        // Read pixels from scaled FBO -> PBO (Returns immediately-ish)
        // Note: use GL_BGRA usually, as it's faster on most GPUs, we swap in FFmpeg
        GlStateManager._readPixels(0, 0, outputWidth, outputHeight, GL30.GL_DEPTH_COMPONENT, GL11.GL_UNSIGNED_INT, 0);

        // --- Step 2: Read Data from PREVIOUS Frame (CPU Sync) ---

        // Bind the "Reader" PBO
        GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, pboDepthIds[depthNextIndex]);

        // Map the buffer to CPU memory
        ByteBuffer buffer = GL15.glMapBuffer(GL21.GL_PIXEL_PACK_BUFFER, GL15.GL_READ_ONLY);

        ByteBuffer fbCopy;


        if (buffer != null) {
            // copy to new bytebuffer
            fbCopy = ByteBuffer.allocate(buffer.capacity());
            buffer.rewind();
            fbCopy.put(buffer);
            buffer.rewind();
            fbCopy.flip();
            // now unmap mapped buffer since we are done with it
            GL15.glUnmapBuffer(GL21.GL_PIXEL_PACK_BUFFER);
        } else {
            fbCopy = null;
        }

        // Swap indices for next frame
        GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, 0);
        depthIndex = (depthIndex + 1) % 2;
        depthNextIndex = (depthNextIndex + 1) % 2;
        return fbCopy;
    }
}
