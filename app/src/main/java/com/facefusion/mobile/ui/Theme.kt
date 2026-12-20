package com.facefusion.mobile.ui

import android.content.Context
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

val FfRed = Color(0xFFEF4444)
val FfRedDeep = Color(0xFFDC2626)

private val FfLight = lightColorScheme(
    primary = Color(0xFF1D1D1D),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFE4E4E7),
    onPrimaryContainer = Color(0xFF1D1D1D),

    secondary = Color(0xFF52525B),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFF2F3F5),
    onSecondaryContainer = Color(0xFF1D1D1D),

    background = Color(0xFFF7F8FA),
    onBackground = Color(0xFF1D1D1D),

    surface = Color(0xFFFFFFFF),
    onSurface = Color(0xFF1D1D1D),
    surfaceContainerLowest = Color(0xFFFFFFFF),
    surfaceContainerLow = Color(0xFFFFFFFF),
    surfaceContainer = Color(0xFFFFFFFF),
    surfaceContainerHigh = Color(0xFFFFFFFF),
    surfaceContainerHighest = Color(0xFFF4F5F7),
    surfaceBright = Color(0xFFFFFFFF),
    surfaceDim = Color(0xFFE9EAEC),
    surfaceTint = Color(0xFF1D1D1D),
    surfaceVariant = Color(0xFFFFFFFF),
    onSurfaceVariant = Color(0xFF6E6E76),

    outline = Color(0xFFD4D4D8),
    outlineVariant = Color(0xFFE4E4E7),

    error = Color(0xFFDC2626),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFEE2E2),
    onErrorContainer = Color(0xFF7F1D1D),
)

private val FfDark = darkColorScheme(
    primary = Color(0xFFE4E4E7),
    onPrimary = Color(0xFF16161B),
    primaryContainer = Color(0xFF3A3A40),
    onPrimaryContainer = Color(0xFFE4E4E7),

    secondary = Color(0xFF9AA0B4),
    onSecondary = Color(0xFF16161B),
    secondaryContainer = Color(0xFF26262E),
    onSecondaryContainer = Color(0xFFE4E4E7),

    background = Color(0xFF121212),
    onBackground = Color(0xFFE4E4E7),

    surface = Color(0xFF1E1E1E),
    onSurface = Color(0xFFE4E4E7),
    surfaceContainerLowest = Color(0xFF161616),
    surfaceContainerLow = Color(0xFF1E1E1E),
    surfaceContainer = Color(0xFF1E1E1E),
    surfaceContainerHigh = Color(0xFF1E1E1E),
    surfaceContainerHighest = Color(0xFF262626),
    surfaceBright = Color(0xFF2A2A2A),
    surfaceDim = Color(0xFF121212),
    surfaceTint = Color(0xFFE4E4E7),
    surfaceVariant = Color(0xFF1E1E1E),
    onSurfaceVariant = Color(0xFF9CA3AF),

    outline = Color(0xFF33333B),
    outlineVariant = Color(0xFF2A2A32),

    error = Color(0xFFFF6B6B),
    onError = Color(0xFF1A0A0A),
    errorContainer = Color(0xFF3A1D1D),
    onErrorContainer = Color(0xFFFFD5D5),
)

private val FfTypography = Typography(
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        letterSpacing = 0.15.sp,
    ),
    labelLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 14.sp,
        letterSpacing = 0.4.sp,
    ),
)

val WordmarkStyle = TextStyle(
    fontFamily = FontFamily.SansSerif,
    fontSize = 19.sp,
    letterSpacing = 0.2.sp,
)

@Composable
fun FaceFusionTheme(
    darkTheme: Boolean? = null,
    content: @Composable () -> Unit,
) {
    val dark = darkTheme ?: isSystemInDarkTheme()
    MaterialTheme(
        colorScheme = if (dark) FfDark else FfLight,
        typography = FfTypography,
        content = content,
    )
}

object ThemePrefs {
    private const val FILE = "theme_prefs"
    private const val K_DARK = "dark_mode"

    fun load(context: Context): Boolean? {
        val p = context.getSharedPreferences(FILE, Context.MODE_PRIVATE)
        return if (p.contains(K_DARK)) p.getBoolean(K_DARK, false) else null
    }

    fun save(context: Context, dark: Boolean) {
        context.getSharedPreferences(FILE, Context.MODE_PRIVATE)
            .edit().putBoolean(K_DARK, dark).apply()
    }
}
