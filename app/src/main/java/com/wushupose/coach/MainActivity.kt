package com.wushupose.coach

import android.os.Bundle
import androidx.activity.viewModels
import androidx.appcompat.app.AppCompatActivity
import androidx.fragment.app.Fragment
import com.wushupose.coach.databinding.ActivityMainBinding
import com.wushupose.coach.ui.LiveDetectFragment
import com.wushupose.coach.ui.RecordTemplateFragment
import com.wushupose.coach.ui.SharedAppState
import com.wushupose.coach.ui.TemplateManagerFragment

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private val sharedState: SharedAppState by viewModels()
    private var currentNavId: Int = R.id.nav_live_detect

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // Trigger early background model & preset initialization
        sharedState.modelStatus

        if (savedInstanceState == null) {
            showTab(R.id.nav_live_detect, force = true)
        } else {
            currentNavId = savedInstanceState.getInt(KEY_CURRENT_TAB, R.id.nav_live_detect)
        }

        binding.bottomNav.setOnItemSelectedListener { item ->
            showTab(item.itemId, force = false)
            true
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putInt(KEY_CURRENT_TAB, currentNavId)
    }

    fun navigateToLiveDetect() {
        binding.bottomNav.selectedItemId = R.id.nav_live_detect
    }

    private fun showTab(navId: Int, force: Boolean) {
        if (!force && navId == currentNavId) return
        currentNavId = navId
        val fragment: Fragment = when (navId) {
            R.id.nav_record_template -> RecordTemplateFragment()
            R.id.nav_template_manager -> TemplateManagerFragment()
            else -> LiveDetectFragment()
        }
        supportFragmentManager.beginTransaction()
            .replace(R.id.fragmentContainer, fragment)
            .commit()
    }

    companion object {
        private const val KEY_CURRENT_TAB = "current_tab"
    }
}
