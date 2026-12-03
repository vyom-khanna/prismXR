package com.prismxr.live

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.os.Bundle
import android.util.Size
import android.view.Surface
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.OkHttpClient
import org.json.JSONObject
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {
    private val analyzer = Executors.newSingleThreadExecutor()
    private val client = OkHttpClient.Builder().pingInterval(8, TimeUnit.SECONDS).build()
    @Volatile private var stream: PhoneStream? = null
    private var imageAnalysis: ImageAnalysis? = null
    private var cameraAvailable = false
    private lateinit var preview: PreviewView
    private lateinit var status: TextView
    private lateinit var address: EditText
    private lateinit var connect: Button
    private lateinit var verb: TextView
    private lateinit var noun: TextView
    private lateinit var timing: TextView
    private val cameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else showPermission()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        setContentView(R.layout.activity_main)
        preview = findViewById(R.id.preview)
        status = findViewById(R.id.status)
        address = findViewById(R.id.address)
        connect = findViewById(R.id.connect)
        verb = findViewById(R.id.verb)
        noun = findViewById(R.id.noun)
        timing = findViewById(R.id.timing)
        val root = findViewById<View>(R.id.root)
        val result = findViewById<View>(R.id.prediction_panel)
        ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
            val safe = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            val ime = insets.getInsets(WindowInsetsCompat.Type.ime())
            view.updatePadding(safe.left, safe.top, safe.right, maxOf(safe.bottom, ime.bottom))
            result.visibility = if (insets.isVisible(WindowInsetsCompat.Type.ime())) View.GONE else View.VISIBLE
            insets
        }
        address.setText(getPreferences(MODE_PRIVATE).getString("laptop_address", ""))
        prefillPairingAddress(intent)
        address.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_GO && cameraAvailable && stream == null) {
                connectToLaptop()
                true
            } else false
        }
        connect.setOnClickListener {
            when {
                stream != null -> disconnect(getString(R.string.disconnected))
                cameraAvailable -> connectToLaptop()
                hasCameraPermission() -> startCamera()
                else -> cameraPermission.launch(Manifest.permission.CAMERA)
            }
        }
        if (hasCameraPermission()) startCamera() else {
            showPermission()
            if (savedInstanceState == null) cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        prefillPairingAddress(intent)
    }

    private fun prefillPairingAddress(intent: Intent) {
        val candidate = intent.getStringExtra("prism_pairing_address") ?: return
        // The phone still requires a deliberate Connect tap to stream its camera.
        if (stream == null && candidate.length <= 512 && candidate.startsWith("ws://")) {
            address.setText(candidate)
        }
    }

    private fun hasCameraPermission() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun showPermission() {
        status.setText(R.string.permission_required)
        connect.setText(R.string.permission_action)
    }

    private fun startCamera() {
        connect.isEnabled = false
        val camera = ProcessCameraProvider.getInstance(this)
        camera.addListener({
            if (isDestroyed) return@addListener
            try {
                val provider = camera.get()
                val selector = if (provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)) {
                    CameraSelector.DEFAULT_BACK_CAMERA
                } else CameraSelector.DEFAULT_FRONT_CAMERA
                val rotation = preview.display?.rotation ?: Surface.ROTATION_0
                val cameraPreview = Preview.Builder().build().also { it.surfaceProvider = preview.surfaceProvider }
                val resolution = ResolutionSelector.Builder().setResolutionStrategy(ResolutionStrategy(
                    Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                )).build()
                val analysis = ImageAnalysis.Builder()
                    .setResolutionSelector(resolution)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setTargetRotation(rotation)
                    .build()
                analysis.setAnalyzer(analyzer) { pixelBuffer ->
                    try {
                        stream?.offer(pixelBuffer)
                    } finally {
                        pixelBuffer.close()
                    }
                }
                provider.bindToLifecycle(this, selector, cameraPreview, analysis)
                imageAnalysis = analysis
                cameraAvailable = true
                status.setText(R.string.disconnected)
                connect.setText(R.string.connect)
            } catch (_: Exception) {
                status.setText(R.string.camera_error)
                connect.setText(R.string.try_camera)
            } finally {
                connect.isEnabled = true
            }
        }, ContextCompat.getMainExecutor(this))
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        preview.post { imageAnalysis?.targetRotation = preview.display?.rotation ?: Surface.ROTATION_0 }
    }

    private fun connectToLaptop() {
        val pasted = address.text.toString().trim().trim('`', '"', '\'')
        val embeddedUrl = Regex("wss?://[^\\s`\"']+", RegexOption.IGNORE_CASE).find(pasted)?.value
        val enteredUrl = embeddedUrl ?: if ("://" in pasted) pasted else "ws://$pasted"
        val httpUrl = when {
            enteredUrl.startsWith("ws://", ignoreCase = true) -> ("http://" + enteredUrl.substring(5)).toHttpUrlOrNull()
            enteredUrl.startsWith("wss://", ignoreCase = true) -> ("https://" + enteredUrl.substring(6)).toHttpUrlOrNull()
            else -> null
        }
        if (httpUrl == null) {
            address.error = getString(R.string.invalid_address)
            return
        }
        if (httpUrl.encodedPath == "/") {
            address.error = getString(R.string.missing_pairing_code)
            return
        }
        val url = (if (httpUrl.isHttps) "wss://" else "ws://") + httpUrl.toString().substringAfter("://")
        address.error = null
        address.setText(url)
        WindowCompat.getInsetsController(window, address).hide(WindowInsetsCompat.Type.ime())
        address.clearFocus()
        address.isEnabled = false
        connect.setText(R.string.disconnect)
        status.setText(R.string.connecting)
        lateinit var candidate: PhoneStream
        candidate = PhoneStream(
            onReady = { runOnUiThread {
                if (candidate === stream) {
                    status.setText(R.string.waiting)
                    getPreferences(MODE_PRIVATE).edit().putString("laptop_address", url).apply()
                }
            } },
            onPrediction = { prediction -> runOnUiThread {
                if (candidate === stream) render(prediction)
            } },
            onEnd = { detail -> runOnUiThread {
                if (candidate === stream) disconnect(detail ?: getString(R.string.connection_failed))
            } },
        )
        stream = candidate
        candidate.connect(client, url)
    }

    private fun render(prediction: JSONObject) {
        fun label(key: String): String {
            val item = prediction.optJSONArray(key)?.optJSONObject(0) ?: return getString(R.string.no_prediction)
            return getString(R.string.prediction, item.optString("label").replace(':', ' '),
                (item.optDouble("score", 0.0) * 100).roundToInt())
        }
        if (status.text != getString(R.string.streaming)) status.setText(R.string.streaming)
        verb.text = label("verbs")
        noun.text = label("nouns")
        timing.text = getString(R.string.timing, prediction.optDouble("inference_ms", 0.0).roundToInt(),
            prediction.optDouble("latency_ms", 0.0).roundToInt())
    }

    private fun disconnect(message: String) {
        val old = stream
        stream = null
        old?.close()
        address.isEnabled = true
        connect.setText(R.string.connect)
        status.text = message
        verb.setText(R.string.no_prediction)
        noun.setText(R.string.no_prediction)
        timing.setText(R.string.waiting_timing)
    }

    override fun onStop() {
        super.onStop()
        if (stream != null) disconnect(getString(R.string.disconnected))
    }

    override fun onDestroy() {
        imageAnalysis?.clearAnalyzer()
        analyzer.shutdown()
        client.dispatcher.executorService.shutdown()
        client.connectionPool.evictAll()
        super.onDestroy()
    }
}
