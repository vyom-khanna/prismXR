package com.prismxr.live

import android.graphics.Bitmap
import androidx.camera.core.ImageProxy
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString.Companion.toByteString
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.util.concurrent.atomic.AtomicBoolean

internal class PhoneStream(
    private val onReady: () -> Unit,
    private val onPrediction: (JSONObject) -> Unit,
    private val onEnd: (String?) -> Unit,
) : WebSocketListener() {
    @Volatile private var socket: WebSocket? = null
    @Volatile private var ready = false
    private val inFlight = AtomicBoolean(false)
    private val encoded = ByteArrayOutputStream(48 * 1024)
    private var lastFrameNanos = -30_000_000L

    fun connect(client: OkHttpClient, address: String) {
        socket = client.newWebSocket(Request.Builder().url(address).build(), this)
    }

    fun offer(image: ImageProxy) {
        val connection = socket ?: return
        val timestamp = image.imageInfo.timestamp
        // Keep the native preview independent. Encode only when the peer has read the last frame.
        if (!ready || timestamp - lastFrameNanos < 30_000_000L || !inFlight.compareAndSet(false, true)) return
        lastFrameNanos = timestamp
        try {
            encoded.reset()
            encoded.write(image.imageInfo.rotationDegrees / 90)
            val bitmap = image.toBitmap()
            val success = try {
                bitmap.compress(Bitmap.CompressFormat.JPEG, 76, encoded)
            } finally {
                bitmap.recycle()
            }
            if (!success || !connection.send(encoded.toByteArray().toByteString())) {
                inFlight.set(false)
            }
        } catch (_: RuntimeException) {
            close()
            onEnd("Couldn’t encode the camera frame")
        }
    }

    override fun onMessage(webSocket: WebSocket, text: String) {
        val message = runCatching { JSONObject(text) }.getOrNull() ?: return
        when (message.optString("type")) {
            "ready" -> {
                ready = true
                onReady()
            }
            "ack" -> inFlight.set(false)
            "prediction" -> onPrediction(message)
        }
    }

    override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
        ready = false
        webSocket.close(1000, null)
        onEnd(reason.take(96).ifBlank { null })
    }

    override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
        ready = false
        onEnd(null)
    }

    fun close() {
        ready = false
        socket?.cancel()
        socket = null
    }
}
