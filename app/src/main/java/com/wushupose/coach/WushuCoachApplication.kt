package com.wushupose.coach

import android.app.Application
import com.wushupose.coach.crash.CrashHandler

class WushuCoachApplication : Application() {
    override fun onCreate() {
        super.onCreate()
        CrashHandler.install(this)
    }
}
