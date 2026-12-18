package com.facefusion.mobile.ui

import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Favorite
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.facefusion.mobile.ApiService
import com.facefusion.mobile.BuildConfig
import com.facefusion.mobile.ModelDownload
import com.facefusion.mobile.ModelPaths
import com.facefusion.mobile.R
import java.io.File

data class SavedFace(
    val uri: android.net.Uri,
    val thumb: android.graphics.Bitmap,
    val addedMs: Long,
)

data class ModelRow(
    val label: String,
    val fileName: String,
    val bytes: Long,
    val present: Boolean,
    val required: Boolean,
    val files: List<String> = listOf(fileName),
)

data class ModelSection(
    val title: String,
    val summary: String,
    val rows: List<ModelRow>,
    val active: Boolean,
    val note: String? = null,
)

data class DeviceUi(
    val ok: Boolean = false,
    val arch: Int = 0,
    val vtcmMb: Int = 0,
    val soc: Int = 0,
    val tier: String = "",
    val fp16: String = "unknown",
    val backend: String = "",
    val gpu: Boolean = false,
)

private fun mb(bytes: Long) = "%.1f MB".format(bytes / 1048576.0)

@Composable
fun SettingsScreen(
    sections: List<ModelSection>,
    guidanceTier: String,
    onSelectGuidanceTier: (String) -> Unit,
    downloadSource: String,
    onSelectDownloadSource: (String) -> Unit,
    extraFiles: List<File>,
    modelDirPath: String,
    device: DeviceUi,
    onAcquireFiles: (List<String>) -> Unit,
    onCancelAcquire: () -> Unit,
    onUploadSlot: (String) -> Unit,
    onUploadBulk: () -> Unit,
    onDeleteModel: (ModelRow) -> Unit,
    onDeleteExtraFile: (String) -> Unit,
    onApiToggle: (on: Boolean, lan: Boolean) -> Unit,
    onApiLan: (Boolean) -> Unit,
    onShareBugReport: () -> Unit,
    darkTheme: Boolean? = null,
    onSetTheme: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    var confirming by remember { mutableStateOf<ModelRow?>(null) }
    var tab by rememberSaveable { mutableStateOf(0) }

    Column(modifier.fillMaxSize()) {
        TabRow(selectedTabIndex = tab) {
            listOf(
                R.string.set_tab_models,
                R.string.set_tab_device,
                R.string.set_tab_api,
                R.string.set_tab_about,
            ).forEachIndexed { i, res ->
                Tab(
                    selected = tab == i,
                    onClick = { tab = i },
                    text = { Text(stringResource(res)) },
                    modifier = Modifier.testTag("settings_tab_$i"),
                )
            }
        }

        var tabDrag by remember { mutableStateOf(0f) }
        Column(
            Modifier
                .fillMaxSize()
                .pointerInput(tab) {
                    detectHorizontalDragGestures(
                        onDragEnd = {
                            val step = if (tabDrag < -70f) 1 else if (tabDrag > 70f) -1 else 0
                            tabDrag = 0f
                            if (step != 0) tab = (tab + step).coerceIn(0, 3)
                        },
                        onDragCancel = { tabDrag = 0f },
                    ) { change, amount ->
                        tabDrag += amount
                        change.consume()
                    }
                }
                .verticalScroll(rememberScrollState())
                .padding(start = 16.dp, end = 16.dp, top = 14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            if (tab == 0) {
                val activeRows = sections.firstOrNull { it.active }?.rows.orEmpty()
                val missingRows = activeRows.filter { !it.present }
                val missingCount = missingRows.size
                val missingFiles = missingRows.flatMap { it.files }

                Caption(stringResource(R.string.set_models_guide_title))
                Card(Modifier.fillMaxWidth()) {
                    Column(
                        Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            stringResource(R.string.set_models_guide_body),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        Text(
                            if (missingCount > 0) {
                                stringResource(R.string.set_models_missing_to_fetch, missingCount)
                            } else {
                                stringResource(R.string.set_models_all_present)
                            },
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.primary,
                            fontWeight = FontWeight.Medium,
                        )
                        Text(
                            com.facefusion.mobile.NativePipe.runtimeNote(),
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        Text(
                            stringResource(R.string.set_models_dir_label) + ": " + modelDirPath,
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        Row(
                            Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Text(
                                stringResource(R.string.set_models_source),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            FilterChip(
                                selected = downloadSource == ModelDownload.SOURCE_HF,
                                onClick = { onSelectDownloadSource(ModelDownload.SOURCE_HF) },
                                enabled = !ModelDownload.running,
                                label = { Text(stringResource(R.string.set_source_hf)) },
                                modifier = Modifier.testTag("source_chip_hf"),
                            )
                            FilterChip(
                                selected = downloadSource == ModelDownload.SOURCE_MIRROR,
                                onClick = { onSelectDownloadSource(ModelDownload.SOURCE_MIRROR) },
                                enabled = !ModelDownload.running,
                                label = { Text(stringResource(R.string.set_source_mirror)) },
                                modifier = Modifier.testTag("source_chip_mirror"),
                            )
                        }
                        if (downloadSource == ModelDownload.SOURCE_MIRROR) {
                            Text(
                                stringResource(R.string.set_models_source_clean),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        if (ModelDownload.running && ModelDownload.currentName.isNotEmpty()) {
                            val bytesLabel = if (ModelDownload.totalBytes > 0L) {
                                "${ModelDownload.currentName}  (${mb(ModelDownload.downloadedBytes)} / ${mb(ModelDownload.totalBytes)})"
                            } else if (ModelDownload.downloadedBytes > 0L) {
                                "${ModelDownload.currentName}  (${mb(ModelDownload.downloadedBytes)})"
                            } else {
                                ModelDownload.currentName
                            }
                            Text(
                                bytesLabel,
                                style = MaterialTheme.typography.bodySmall,
                                fontFamily = FontFamily.Monospace,
                            )
                            if (ModelDownload.progress >= 0f) {
                                LinearProgressIndicator(
                                    progress = { ModelDownload.progress },
                                    modifier = Modifier.fillMaxWidth(),
                                )
                            } else {
                                LinearProgressIndicator(Modifier.fillMaxWidth())
                            }
                        }
                        ModelDownload.error?.let { err ->
                            Text(
                                err,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.error,
                            )
                        }
                        Row(
                            Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            if (ModelDownload.running) {
                                OutlinedButton(
                                    onClick = onCancelAcquire,
                                    modifier = Modifier
                                        .weight(1f)
                                        .testTag("cancel_acquire_button"),
                                ) {
                                    Text(stringResource(R.string.set_cancel))
                                }
                            } else {
                                Button(
                                    onClick = { onAcquireFiles(missingFiles) },
                                    enabled = missingFiles.isNotEmpty(),
                                    modifier = Modifier
                                        .weight(1f)
                                        .testTag("acquire_missing_button"),
                                ) {
                                    Text(stringResource(R.string.set_download_missing))
                                }
                            }
                            OutlinedButton(
                                onClick = onUploadBulk,
                                enabled = !ModelDownload.running,
                                modifier = Modifier
                                    .weight(1f)
                                    .testTag("upload_bin_bulk_button"),
                            ) {
                                Icon(Icons.Default.Add, contentDescription = null, modifier = Modifier.size(18.dp))
                                Spacer(Modifier.width(6.dp))
                                Text(stringResource(R.string.set_upload_bulk))
                            }
                        }
                    }
                }

                Caption(stringResource(R.string.set_models_tier_picker))
                Card(Modifier.fillMaxWidth()) {
                    Column(
                        Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            stringResource(R.string.set_models_tier_hint),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        Row(
                            Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            ModelPaths.ALL_TIERS.forEach { tierValue ->
                                FilterChip(
                                    selected = guidanceTier == tierValue,
                                    onClick = { onSelectGuidanceTier(tierValue) },
                                    label = { Text(tierValue, fontFamily = FontFamily.Monospace) },
                                    modifier = Modifier.testTag("tier_chip_$tierValue"),
                                )
                            }
                        }
                    }
                }

                val modelCard: @Composable (List<ModelRow>, Boolean) -> Unit = { rows, allowUpload ->
                    Card(Modifier.fillMaxWidth()) {
                        Column(Modifier.padding(vertical = 4.dp)) {
                            rows.forEachIndexed { i, m ->
                                if (i > 0) {
                                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
                                }
                                Column(
                                    Modifier
                                        .fillMaxWidth()
                                        .padding(start = 14.dp, end = 8.dp, top = 10.dp, bottom = 4.dp),
                                ) {
                                    Text(m.label, style = MaterialTheme.typography.bodyMedium)
                                    val expectedList =
                                        if (m.files.size > 1) m.files.joinToString(", ")
                                        else m.fileName
                                    Text(
                                        if (m.present) {
                                            "$expectedList   ${mb(m.bytes)}   ${stringResource(R.string.set_models_ready_status)}"
                                        } else {
                                            stringResource(
                                                R.string.set_models_expected_files,
                                                expectedList,
                                            ) + " — " + stringResource(R.string.set_models_missing_status)
                                        },
                                        style = MaterialTheme.typography.bodySmall,
                                        fontFamily = FontFamily.Monospace,
                                        fontSize = 10.sp,
                                        color = if (m.present) {
                                            MaterialTheme.colorScheme.primary
                                        } else {
                                            MaterialTheme.colorScheme.onSurfaceVariant
                                        },
                                    )
                                    Row(
                                        Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.End,
                                        verticalAlignment = Alignment.CenterVertically,
                                    ) {
                                        if (!m.present) {
                                            TextButton(
                                                onClick = { onAcquireFiles(m.files) },
                                                enabled = !ModelDownload.running,
                                                modifier = Modifier.testTag("download_model_${m.fileName}"),
                                            ) {
                                                Text(stringResource(R.string.set_download))
                                            }
                                        }
                                        if (allowUpload) {
                                            TextButton(
                                                onClick = {
                                                    if (m.files.size == 1) onUploadSlot(m.fileName)
                                                    else onUploadBulk()
                                                },
                                                enabled = !ModelDownload.running,
                                                modifier = Modifier.testTag("upload_model_${m.fileName}"),
                                            ) {
                                                Text(
                                                    stringResource(
                                                        when {
                                                            m.present -> R.string.set_replace
                                                            m.files.size > 1 -> R.string.set_upload_multi_slot
                                                            else -> R.string.set_upload
                                                        }
                                                    )
                                                )
                                            }
                                        }
                                        if (m.present) {
                                            TextButton(
                                                onClick = { confirming = m },
                                                enabled = !ModelDownload.running,
                                                modifier = Modifier.testTag("delete_model_${m.fileName}"),
                                            ) {
                                                Text(
                                                    stringResource(R.string.set_delete),
                                                    color = MaterialTheme.colorScheme.error,
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                sections.forEach { section ->
                    val onDisk = section.rows.filter { it.present }.sumOf { it.bytes }
                    val summary = stringResource(
                        R.string.set_models_summary,
                        section.rows.count { it.present },
                        section.rows.size,
                        mb(onDisk),
                    )
                    if (section.active) {
                        Caption(section.title)
                        Text(
                            summary,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        modelCard(section.rows, true)
                    } else {
                        var open by rememberSaveable(section.title) { mutableStateOf(false) }
                        Accordion(section.title, summary, open, { open = !open }) {
                            Text(
                                section.note ?: stringResource(R.string.set_models_inactive_note),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Spacer(Modifier.height(8.dp))
                            modelCard(section.rows, true)
                        }
                    }
                    Spacer(Modifier.height(6.dp))
                }

                if (extraFiles.isNotEmpty()) {
                    Caption(stringResource(R.string.set_models_extra_title))
                    Card(Modifier.fillMaxWidth()) {
                        Column(Modifier.padding(vertical = 4.dp)) {
                            Text(
                                stringResource(R.string.set_models_extra_note),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp),
                            )
                            extraFiles.forEach { f ->
                                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
                                Row(
                                    Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 14.dp, vertical = 8.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Column(Modifier.weight(1f)) {
                                        Text(
                                            f.name,
                                            style = MaterialTheme.typography.bodySmall,
                                            fontFamily = FontFamily.Monospace,
                                        )
                                        Text(
                                            mb(f.length()),
                                            style = MaterialTheme.typography.bodySmall,
                                            fontSize = 10.sp,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        )
                                    }
                                    TextButton(
                                        onClick = { onDeleteExtraFile(f.name) },
                                        enabled = !ModelDownload.running,
                                        modifier = Modifier.testTag("delete_extra_${f.name}"),
                                    ) {
                                        Text(
                                            stringResource(R.string.set_delete),
                                            color = MaterialTheme.colorScheme.error,
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
                Spacer(Modifier.height(6.dp))
            }

            if (tab == 1) {
                Caption(stringResource(R.string.set_theme_title))
                Card(Modifier.fillMaxWidth()) {
                    Row(
                        Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 14.dp, vertical = 10.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        val systemDark = isSystemInDarkTheme()
                        val effectiveDark = darkTheme ?: systemDark
                        Column(Modifier.weight(1f)) {
                            Text(
                                stringResource(R.string.set_theme_dark),
                                style = MaterialTheme.typography.bodyMedium,
                            )
                            Text(
                                stringResource(
                                    if (darkTheme == null) R.string.set_theme_follow_system
                                    else if (effectiveDark) R.string.set_theme_desc_dark
                                    else R.string.set_theme_desc_light
                                ),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        Switch(
                            checked = effectiveDark,
                            onCheckedChange = { onSetTheme(it) },
                            modifier = Modifier.testTag("settings_dark_mode_switch"),
                        )
                    }
                }
                Spacer(Modifier.height(6.dp))

                Caption(stringResource(R.string.set_this_device))
                Card(Modifier.fillMaxWidth()) {
                    Column(
                        Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        InfoRow(
                            stringResource(R.string.set_runtime),
                            stringResource(
                                if (device.backend.startsWith("onnx")) R.string.set_runtime_onnx
                                else R.string.set_runtime_mlkit
                            ),
                        )
                        Text(
                            com.facefusion.mobile.NativePipe.runtimeNote(),
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                            color = MaterialTheme.colorScheme.primary,
                        )
                        Text(
                            stringResource(R.string.set_mlkit_note),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        InfoRow(
                            stringResource(R.string.set_context_binaries),
                            guidanceTier,
                        )
                    }
                }
                Spacer(Modifier.height(6.dp))

                Caption(stringResource(R.string.set_supported_devices))
                Card(Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(vertical = 4.dp)) {
                        TIERS.forEachIndexed { i, (tier, chipsRes) ->
                            val chips = stringResource(chipsRes)
                            if (i > 0) {
                                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
                            }
                            val active = tier == guidanceTier
                            Row(
                                Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 14.dp, vertical = 9.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(
                                    tier,
                                    style = MaterialTheme.typography.bodyMedium,
                                    fontFamily = FontFamily.Monospace,
                                    fontWeight = if (active) FontWeight.Bold else FontWeight.Normal,
                                    color = if (active) MaterialTheme.colorScheme.onSurface
                                    else MaterialTheme.colorScheme.onSurfaceVariant,
                                    modifier = Modifier.width(64.dp),
                                )
                                Text(
                                    chips,
                                    style = MaterialTheme.typography.bodySmall,
                                    fontSize = 11.sp,
                                    color = if (active) MaterialTheme.colorScheme.onSurface
                                    else MaterialTheme.colorScheme.onSurfaceVariant,
                                    modifier = Modifier.weight(1f),
                                )
                                if (active) {
                                    Text(
                                        stringResource(R.string.set_in_use),
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.primary,
                                    )
                                }
                            }
                        }
                    }
                }
                Spacer(Modifier.height(6.dp))
            }

            if (tab == 2) {
                Caption(stringResource(R.string.set_remote_api))
                Card(Modifier.fillMaxWidth()) {
                    Column(
                        Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Column(Modifier.weight(1f)) {
                                Text(
                                    stringResource(R.string.set_api_title),
                                    style = MaterialTheme.typography.bodyMedium,
                                )
                                Text(
                                    stringResource(R.string.set_api_body),
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            Switch(
                                checked = ApiService.running,
                                onCheckedChange = { onApiToggle(it, ApiService.allowLan) },
                                modifier = Modifier.testTag("settings_api_switch"),
                            )
                        }

                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Column(Modifier.weight(1f)) {
                                Text(
                                    stringResource(R.string.set_api_lan_title),
                                    style = MaterialTheme.typography.bodyMedium,
                                )
                                val exposed = ApiService.allowLan && ApiService.running
                                Text(
                                    stringResource(
                                        when {
                                            exposed -> R.string.set_api_lan_on
                                            ApiService.allowLan -> R.string.set_api_lan_on_pending
                                            else -> R.string.set_api_lan_off
                                        }
                                    ),
                                    style = MaterialTheme.typography.bodySmall,
                                    color = if (exposed) MaterialTheme.colorScheme.error
                                    else MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            Switch(
                                checked = ApiService.allowLan,
                                onCheckedChange = onApiLan,
                                modifier = Modifier.testTag("settings_api_lan_switch"),
                            )
                        }

                        if (ApiService.running) {
                            InfoRow(stringResource(R.string.set_api_open_this), ApiService.address)
                        }
                        if (!ApiService.allowLan) {
                            InfoRow(
                                stringResource(R.string.set_api_over_usb),
                                "adb forward tcp:8760 tcp:8760",
                            )
                        }
                        ApiService.error?.let {
                            Text(
                                stringResource(R.string.set_api_failed, it),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.error,
                            )
                        }

                        if (ApiService.log.isNotEmpty()) {
                            Text(
                                ApiService.log.trimEnd().lines().takeLast(4)
                                    .joinToString(System.lineSeparator()),
                                style = MaterialTheme.typography.bodySmall,
                                fontFamily = FontFamily.Monospace,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }
            }

            if (tab == 3) {
                Caption(stringResource(R.string.set_bug_report))
                Card(Modifier.fillMaxWidth()) {
                    Column(
                        Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            stringResource(R.string.set_bug_report_body),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        OutlinedButton(
                            onClick = onShareBugReport,
                            modifier = Modifier
                                .fillMaxWidth()
                                .testTag("settings_share_bug_report_button"),
                        ) {
                            Text(stringResource(R.string.set_bug_report_button))
                        }
                    }
                }
                Spacer(Modifier.height(6.dp))

                Caption(stringResource(R.string.set_about))
                val uris = LocalUriHandler.current
                Card(Modifier.fillMaxWidth()) {
                    Column(
                        Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            stringResource(
                                R.string.set_about_version,
                                BuildConfig.VERSION_NAME,
                                BuildConfig.VERSION_CODE,
                            ),
                            style = MaterialTheme.typography.bodyMedium,
                        )
                        Text(
                            stringResource(R.string.set_about_body),
                            style = MaterialTheme.typography.bodySmall,
                        )
                        Text(
                            stringResource(R.string.set_about_author),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        OutlinedButton(
                            onClick = { uris.openUri("https://github.com/AbrahamPaulJ/ff-android") },
                            modifier = Modifier.fillMaxWidth(),
                        ) { Text(stringResource(R.string.set_link_project)) }
                        OutlinedButton(
                            onClick = { uris.openUri("https://github.com/facefusion/facefusion") },
                            modifier = Modifier.fillMaxWidth(),
                        ) { Text(stringResource(R.string.set_link_upstream)) }
                        OutlinedButton(
                            onClick = {
                                uris.openUri("https://github.com/facefusion/facefusion/blob/master/LICENSE.md")
                            },
                            modifier = Modifier.fillMaxWidth(),
                        ) { Text(stringResource(R.string.set_link_licence)) }
                        Text(
                            stringResource(R.string.set_licence_note),
                            style = MaterialTheme.typography.bodySmall,
                            fontSize = 11.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
                Spacer(Modifier.height(6.dp))

                Caption(stringResource(R.string.set_support))
                Card(Modifier.fillMaxWidth()) {
                    Column(
                        Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            stringResource(R.string.set_support_body),
                            style = MaterialTheme.typography.bodySmall,
                        )
                        Button(
                            onClick = { uris.openUri("https://buymeacoffee.com/abrahampaulj") },
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Icon(
                                Icons.Filled.Favorite,
                                contentDescription = null,
                                modifier = Modifier.size(18.dp),
                            )
                            Spacer(Modifier.width(8.dp))
                            Text(stringResource(R.string.set_support_coffee))
                        }
                        Text(
                            stringResource(R.string.set_support_more),
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(top = 4.dp),
                        )
                        for ((name, body, url) in listOf(
                            Triple(
                                "Nightmare Mobile",
                                R.string.set_support_nightmare,
                                "https://github.com/AbrahamPaulJ/nightmare-mobile",
                            ),
                            Triple(
                                "npuforge",
                                R.string.set_support_npuforge,
                                "https://github.com/AbrahamPaulJ/npuforge",
                            ),
                        )) {
                            OutlinedCard(
                                onClick = { uris.openUri(url) },
                                modifier = Modifier.fillMaxWidth(),
                            ) {
                                Column(Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
                                    Text(name, style = MaterialTheme.typography.titleSmall)
                                    Text(
                                        stringResource(body),
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                }
                            }
                        }
                    }
                }
                Spacer(Modifier.height(16.dp))
            }
        }
    }

    confirming?.let { m ->
        AlertDialog(
            onDismissRequest = { confirming = null },
            title = { Text(stringResource(R.string.set_delete_title, m.label)) },
            text = {
                Text(stringResource(R.string.set_delete_body, m.fileName, mb(m.bytes)))
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        onDeleteModel(m)
                        confirming = null
                    }
                ) {
                    Text(
                        stringResource(R.string.set_delete),
                        color = MaterialTheme.colorScheme.error,
                    )
                }
            },
            dismissButton = {
                TextButton(onClick = { confirming = null }) {
                    Text(stringResource(R.string.set_cancel))
                }
            },
        )
    }
}

@Composable
private fun InfoRow(label: String, value: String) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text(
            label,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.weight(1f),
        )
        Text(
            value,
            style = MaterialTheme.typography.bodyMedium,
            fontFamily = FontFamily.Monospace,
        )
    }
}

private val TIERS = listOf(
    "v68" to R.string.tier_v68,
    "v73" to R.string.tier_v73,
    "v79" to R.string.tier_v79,
    "v81" to R.string.tier_v81,
    "v81s97" to R.string.tier_v81s97,
)
