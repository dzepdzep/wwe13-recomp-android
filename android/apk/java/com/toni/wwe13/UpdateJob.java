package com.toni.wwe13;

import android.app.job.JobParameters;
import android.app.job.JobService;

/** Once a day, while "Check for updates" is on: a notification when GitHub has a newer release (Updater.schedule). */
public class UpdateJob extends JobService {
    @Override
    public boolean onStartJob(JobParameters params) {
        new Thread(() -> {
            Updater.checkAndNotify(getApplicationContext());
            jobFinished(params, false);
        }).start();
        return true;
    }

    @Override
    public boolean onStopJob(JobParameters params) {
        return false;  // (tomorrow's run will do)
    }
}
