package com.facefusion.mobile

import androidx.compose.foundation.layout.*
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Info
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.facefusion.mobile.ui.Accordion
import kotlin.math.roundToInt

@Composable
fun OptionCard(
    title: String,
    summary: String,
    expanded: Boolean,
    onToggle: () -> Unit,
    content: @Composable ColumnScope.() -> Unit,
) = Accordion(title, summary, expanded, onToggle, content = content)

@Composable
fun OptionSlider(
    label: String,
    value: Float,
    onChange: (Float) -> Unit,
    range: ClosedFloatingPointRange<Float> = 0f..1f,
    step: Float = 0.05f,
    format: (Float) -> String = { "%.2f".format(it) },
    hint: String? = null,
    enabled: Boolean = true,
) {
    val steps = ((range.endInclusive - range.start) / step).roundToInt() - 1
    Column(Modifier.padding(top = 6.dp)) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(
                label,
                style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.weight(1f)
            )
            Text(
                format(value),
                style = MaterialTheme.typography.bodyMedium,
                fontFamily = FontFamily.Monospace
            )
        }
        Slider(
            value = value,
            onValueChange = onChange,
            valueRange = range,
            steps = if (steps > 0) steps else 0,
            enabled = enabled,
            modifier = Modifier.fillMaxWidth().height(28.dp),
        )
        if (hint != null) {
            Text(hint, style = MaterialTheme.typography.bodySmall, fontSize = 11.sp)
        }
    }
}

@Composable
fun <T> OptionSegments(
    label: String,
    options: List<Pair<T, String>>,
    selected: T,
    onSelect: (T) -> Unit,
    hint: String? = null,
    enabled: Boolean = true,
) {
    Column(Modifier.padding(top = 8.dp)) {
        Text(label, style = MaterialTheme.typography.bodyMedium)
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth().padding(top = 4.dp)) {
            options.forEachIndexed { i, (value, text) ->
                SegmentedButton(
                    selected = value == selected,
                    onClick = { onSelect(value) },
                    shape = SegmentedButtonDefaults.itemShape(i, options.size),
                    enabled = enabled,
                ) { Text(text, maxLines = 1, textAlign = TextAlign.Center, fontSize = 13.sp) }
            }
        }
        if (hint != null) {
            Text(
                hint,
                style = MaterialTheme.typography.bodySmall,
                fontSize = 11.sp,
                modifier = Modifier.padding(top = 2.dp)
            )
        }
    }
}

fun swapperDisplay(name: String): String = when (name) {
    "hyperswap" -> "hyperswap 1a"
    "hyperswap_1b" -> "hyperswap 1b"
    "hyperswap_1c" -> "hyperswap 1c"
    "inswapper" -> "inswapper 128"
    else -> name
}

fun swapperShort(name: String): String = when (name) {
    "hyperswap" -> "1a"
    "hyperswap_1b" -> "1b"
    "hyperswap_1c" -> "1c"
    "inswapper" -> "in128"
    else -> name
}

fun swapperOptions(
    hyperswap1bAvailable: Boolean,
    hyperswap1cAvailable: Boolean,
    inswapperAvailable: Boolean = false,
): List<Pair<String, String>> = buildList {
    add("hyperswap" to swapperShort("hyperswap"))
    if (hyperswap1bAvailable) add("hyperswap_1b" to swapperShort("hyperswap_1b"))
    if (hyperswap1cAvailable) add("hyperswap_1c" to swapperShort("hyperswap_1c"))
    if (inswapperAvailable) add("inswapper" to swapperShort("inswapper"))
}

@Composable
fun SwapperSegments(
    swapper: String,
    hyperswap1bAvailable: Boolean,
    hyperswap1cAvailable: Boolean,
    inswapperAvailable: Boolean = false,
    onChange: (String) -> Unit,
    enabled: Boolean = true,
) {
    val models = swapperOptions(hyperswap1bAvailable, hyperswap1cAvailable, inswapperAvailable)
    if (models.size > 1) {
        OptionSegments(
            stringResource(R.string.opt_swapper),
            models,
            swapper,
            onChange,
            enabled = enabled,
        )
    }
}

@Composable
fun SwapperInfoButton() {
    var show by rememberSaveable { mutableStateOf(false) }
    IconButton(
        onClick = { show = true },
        modifier = Modifier.testTag("swapper_info_button"),
    ) {
        Icon(
            Icons.Filled.Info,
            contentDescription = stringResource(R.string.opt_model_info),
            tint = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.size(18.dp),
        )
    }
    if (show) {
        AlertDialog(
            onDismissRequest = { show = false },
            title = { Text(stringResource(R.string.swapper_info_title)) },
            text = { Text(stringResource(R.string.swapper_info_body)) },
            confirmButton = {
                TextButton(onClick = { show = false }) {
                    Text(stringResource(R.string.live_assign_help_gotit))
                }
            },
        )
    }
}

@Composable
fun <T> OptionSteps(
    label: String,
    options: List<Pair<T, String>>,
    selected: T,
    onSelect: (T) -> Unit,
    hint: String? = null,
    enabled: Boolean = true,
) {
    if (options.size < 2) return
    val index = options.indexOfFirst { it.first == selected }.coerceAtLeast(0)
    Column(Modifier.padding(top = 8.dp)) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(
                label,
                style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.weight(1f)
            )
            Text(
                options[index].second,
                style = MaterialTheme.typography.bodyMedium,
                fontFamily = FontFamily.Monospace
            )
        }
        Slider(
            value = index.toFloat(),
            onValueChange = { onSelect(options[it.roundToInt().coerceIn(options.indices)].first) },
            valueRange = 0f..(options.size - 1).toFloat(),
            steps = (options.size - 2).coerceAtLeast(0),
            enabled = enabled,
            modifier = Modifier.fillMaxWidth().height(28.dp),
        )
        Layout(
            content = {
                options.forEachIndexed { i, (_, text) ->
                    Text(
                        text,
                        style = MaterialTheme.typography.bodySmall,
                        fontSize = 10.sp,
                        maxLines = 1,
                        color = if (i == index) MaterialTheme.colorScheme.onSurface
                        else MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            },
            modifier = Modifier.fillMaxWidth(),
        ) { measurables, constraints ->
            val placeables = measurables.map { it.measure(constraints.copy(minWidth = 0)) }
            val width = constraints.maxWidth
            val inset = 10.dp.roundToPx()
            val travel = (width - inset * 2).coerceAtLeast(0)
            val last = (placeables.size - 1).coerceAtLeast(1)
            layout(width, placeables.maxOfOrNull { it.height } ?: 0) {
                placeables.forEachIndexed { i, p ->
                    val centre = inset + travel * i / last
                    p.placeRelative((centre - p.width / 2).coerceIn(0, width - p.width), 0)
                }
            }
        }
        if (hint != null) {
            Text(
                hint,
                style = MaterialTheme.typography.bodySmall,
                fontSize = 11.sp,
                modifier = Modifier.padding(top = 2.dp)
            )
        }
    }
}

@Composable
fun FaceSwapperCard(
    opts: SwapOptions,
    onChange: (SwapOptions) -> Unit,
    expanded: Boolean,
    onToggle: () -> Unit,
    hyperswap1bAvailable: Boolean = false,
    hyperswap1cAvailable: Boolean = false,
    inswapperAvailable: Boolean = false,
) {
    val summary = stringResource(
        R.string.opt_swapper_summary,
        "%.2f".format(opts.weight),
        opts.pixelBoostLabel,
        swapperDisplay(opts.swapper)
    )
    OptionCard(stringResource(R.string.opt_face_swapper), summary, expanded, onToggle) {
        OptionSlider(
            stringResource(R.string.opt_weight),
            opts.weight,
            { onChange(opts.copy(weight = it)) },
            hint = when {
                opts.weight > 0.55f -> stringResource(R.string.opt_weight_hint_high)
                opts.weight < 0.45f -> stringResource(R.string.opt_weight_hint_low)
                else -> stringResource(R.string.opt_weight_hint_default)
            },
        )
        OptionSegments(
            stringResource(R.string.opt_pixel_boost),
            listOf(1 to "256", 2 to "512", 3 to "768", 4 to "1024"),
            opts.pixelBoost,
            { onChange(opts.copy(pixelBoost = it)) },
            hint = if (opts.pixelBoost == 1) {
                stringResource(R.string.opt_pixel_boost_native)
            } else {
                stringResource(R.string.opt_pixel_boost_cost, opts.invocationsPerFace)
            },
        )
        SwapperSegments(
            opts.swapper,
            hyperswap1bAvailable,
            hyperswap1cAvailable,
            inswapperAvailable,
            { onChange(opts.copy(swapper = it)) },
        )
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                stringResource(R.string.opt_model_info),
                style = MaterialTheme.typography.bodySmall,
                fontSize = 11.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            SwapperInfoButton()
        }
    }
}

@Composable
fun FaceMaskerCard(
    opts: SwapOptions,
    onChange: (SwapOptions) -> Unit,
    expanded: Boolean,
    onToggle: () -> Unit,
) {
    var perEdge by rememberSaveable { mutableStateOf(opts.maskPadding.distinct().size > 1) }
    val pad = opts.maskPadding
    val padLabel = if (pad.distinct().size == 1) "${pad[0]}" else pad.joinToString("/")
    OptionCard(
        stringResource(R.string.opt_face_masker),
        stringResource(R.string.opt_masker_summary, "%.2f".format(opts.maskBlur), padLabel),
        expanded,
        onToggle
    ) {
        OptionSlider(
            stringResource(R.string.opt_blur),
            opts.maskBlur,
            { onChange(opts.copy(maskBlur = it)) },
            hint = stringResource(R.string.opt_blur_hint)
        )

        if (!perEdge) {
            OptionSlider(
                stringResource(R.string.opt_padding),
                pad[0].toFloat(),
                { onChange(opts.copy(maskPadding = List(4) { _ -> it.roundToInt() })) },
                range = 0f..100f,
                step = 1f,
                format = { "${it.roundToInt()}" },
                hint = stringResource(R.string.opt_padding_hint),
            )
        } else {
            listOf(
                R.string.opt_edge_top,
                R.string.opt_edge_right,
                R.string.opt_edge_bottom,
                R.string.opt_edge_left
            ).map { stringResource(it) }.forEachIndexed { i, name ->
                OptionSlider(
                    name,
                    pad[i].toFloat(),
                    { v ->
                        onChange(
                            opts.copy(
                                maskPadding = pad.toMutableList().also { it[i] = v.roundToInt() }
                            )
                        )
                    },
                    range = 0f..100f,
                    step = 1f,
                    format = { "${it.roundToInt()}" },
                )
            }
        }
        Row(
            Modifier.fillMaxWidth().padding(top = 4.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                stringResource(R.string.opt_padding_per_edge),
                style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.weight(1f)
            )
            Switch(
                checked = perEdge,
                onCheckedChange = { on ->
                    perEdge = on
                    if (!on) onChange(opts.copy(maskPadding = List(4) { _ -> pad.max() }))
                }
            )
        }
    }
}

@Composable
fun FaceDetectorCard(
    opts: SwapOptions,
    onChange: (SwapOptions) -> Unit,
    expanded: Boolean,
    onToggle: () -> Unit,
) {
    OptionCard(
        stringResource(R.string.opt_face_detector),
        stringResource(
            R.string.opt_detector_summary,
            "%.2f".format(opts.detectorScore),
            "%.2f".format(opts.landmarkerScore),
            if (opts.largestOnly) stringResource(R.string.opt_faces_largest_short)
            else stringResource(R.string.opt_faces_every_short)
        ),
        expanded,
        onToggle,
    ) {
        OptionSlider(
            stringResource(R.string.opt_find_faces),
            opts.detectorScore,
            { onChange(opts.copy(detectorScore = it)) },
            hint = stringResource(R.string.opt_find_faces_hint)
        )
        OptionSlider(
            stringResource(R.string.opt_face_alignment),
            opts.landmarkerScore,
            { onChange(opts.copy(landmarkerScore = it)) },
            hint = stringResource(R.string.opt_face_alignment_hint)
        )
        OptionSlider(
            stringResource(R.string.opt_reference_distance),
            opts.referenceDistance,
            { onChange(opts.copy(referenceDistance = it)) },
            hint = stringResource(R.string.opt_reference_distance_hint)
        )
        OptionSegments(
            stringResource(R.string.opt_faces),
            listOf(
                false to stringResource(R.string.opt_faces_every),
                true to stringResource(R.string.opt_faces_largest)
            ),
            opts.largestOnly,
            { onChange(opts.copy(largestOnly = it)) },
            hint = stringResource(R.string.opt_faces_hint),
        )
        OptionSegments(
            stringResource(R.string.opt_fast_video),
            listOf(
                0 to stringResource(R.string.opt_fast_video_off),
                2 to "2", 4 to "4", 8 to "8"
            ),
            opts.trackPeriod,
            { onChange(opts.copy(trackPeriod = it)) },
            hint = stringResource(R.string.opt_fast_video_hint),
        )
        Row(
            Modifier.fillMaxWidth().padding(top = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f).padding(end = 8.dp)) {
                Text(
                    stringResource(R.string.opt_sideways_detection),
                    style = MaterialTheme.typography.bodyMedium,
                )
                Text(
                    stringResource(R.string.opt_sideways_detection_hint),
                    style = MaterialTheme.typography.bodySmall,
                    fontSize = 11.sp,
                )
            }
            Switch(
                checked = opts.sidewaysDetection,
                onCheckedChange = { onChange(opts.copy(sidewaysDetection = it)) },
                modifier = Modifier.testTag("opt_sideways_detection_switch"),
            )
        }
        Row(
            Modifier.fillMaxWidth().padding(top = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f).padding(end = 8.dp)) {
                Text(
                    stringResource(R.string.opt_bw_detection),
                    style = MaterialTheme.typography.bodyMedium,
                )
                Text(
                    stringResource(R.string.opt_bw_detection_hint),
                    style = MaterialTheme.typography.bodySmall,
                    fontSize = 11.sp,
                )
            }
            Switch(
                checked = opts.bwDetection,
                onCheckedChange = { onChange(opts.copy(bwDetection = it)) },
                modifier = Modifier.testTag("opt_bw_detection_switch"),
            )
        }
        Text(
            stringResource(R.string.opt_detector_note),
            style = MaterialTheme.typography.bodySmall,
            fontSize = 11.sp,
            modifier = Modifier.padding(top = 8.dp)
        )
    }
}
