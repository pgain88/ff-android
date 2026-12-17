package com.facefusion.mobile

import android.graphics.Bitmap

internal fun Bitmap.asArgb8888(): Bitmap? =
    if (config == Bitmap.Config.ARGB_8888 && isMutable) this else copy(Bitmap.Config.ARGB_8888, true)
