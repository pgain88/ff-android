package com.facefusion.mobile.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Face
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.facefusion.mobile.R

enum class Screen { Swap, Live, Settings }

@Composable
fun AppScaffold(
    screen: Screen,
    onScreen: (Screen) -> Unit,
    showLive: Boolean = false,
    content: @Composable (PaddingValues) -> Unit,
) {
    BoxWithConstraints(Modifier.fillMaxSize()) {
        val useRail = maxWidth >= 840.dp

        Row(Modifier.fillMaxSize()) {
            if (useRail) {
                NavigationRail(
                    containerColor = MaterialTheme.colorScheme.surface,
                    modifier = Modifier.statusBarsPadding().navigationBarsPadding(),
                ) {
                    Spacer(Modifier.height(12.dp))
                    NavigationRailItem(
                        selected = screen == Screen.Swap,
                        onClick = { onScreen(Screen.Swap) },
                        icon = { Icon(Icons.Default.Face, stringResource(R.string.nav_swap)) },
                        label = { Text(stringResource(R.string.nav_swap)) },
                        modifier = Modifier.testTag("nav_swap"),
                    )
                    if (showLive) {
                        NavigationRailItem(
                            selected = screen == Screen.Live,
                            onClick = { onScreen(Screen.Live) },
                            icon = { Icon(Icons.Default.PlayArrow, stringResource(R.string.nav_live)) },
                            label = { Text(stringResource(R.string.nav_live)) },
                            modifier = Modifier.testTag("nav_live"),
                        )
                    }
                    NavigationRailItem(
                        selected = screen == Screen.Settings,
                        onClick = { onScreen(Screen.Settings) },
                        icon = { Icon(Icons.Default.Settings, stringResource(R.string.nav_settings)) },
                        label = { Text(stringResource(R.string.nav_settings)) },
                        modifier = Modifier.testTag("nav_settings"),
                    )
                }
            }

            Scaffold(
                containerColor = MaterialTheme.colorScheme.background,
                contentWindowInsets = ScaffoldDefaults.contentWindowInsets,
                topBar = {
                    Box(
                        Modifier
                            .fillMaxWidth()
                            .background(MaterialTheme.colorScheme.background),
                    ) {
                        Column {
                            Row(
                                Modifier
                                    .fillMaxWidth()
                                    .statusBarsPadding()
                                    .padding(start = 16.dp, end = 16.dp, top = 8.dp, bottom = 14.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                val brandAlpha =
                                    if (MaterialTheme.colorScheme.background.luminance() < 0.5f) 0.69f else 1f
                                AppMark(modifier = Modifier.alpha(brandAlpha))
                                Wordmark(
                                    Modifier.weight(1f),
                                    color = MaterialTheme.colorScheme.onBackground.copy(alpha = brandAlpha),
                                )
                            }
                            HorizontalDivider(
                                thickness = 1.dp,
                                color = MaterialTheme.colorScheme.surfaceVariant,
                            )
                            Spacer(Modifier.height(10.dp))
                        }
                    }
                },
                bottomBar = {
                    if (!useRail) {
                        NavigationBar {
                            NavigationBarItem(
                                selected = screen == Screen.Swap,
                                onClick = { onScreen(Screen.Swap) },
                                icon = { Icon(Icons.Default.Face, stringResource(R.string.nav_swap)) },
                                label = { Text(stringResource(R.string.nav_swap)) },
                                modifier = Modifier.testTag("nav_swap"),
                            )
                            if (showLive) {
                                NavigationBarItem(
                                    selected = screen == Screen.Live,
                                    onClick = { onScreen(Screen.Live) },
                                    icon = { Icon(Icons.Default.PlayArrow, stringResource(R.string.nav_live)) },
                                    label = { Text(stringResource(R.string.nav_live)) },
                                    modifier = Modifier.testTag("nav_live"),
                                )
                            }
                            NavigationBarItem(
                                selected = screen == Screen.Settings,
                                onClick = { onScreen(Screen.Settings) },
                                icon = { Icon(Icons.Default.Settings, stringResource(R.string.nav_settings)) },
                                label = { Text(stringResource(R.string.nav_settings)) },
                                modifier = Modifier.testTag("nav_settings"),
                            )
                        }
                    }
                },
                content = content,
            )
        }
    }
}
