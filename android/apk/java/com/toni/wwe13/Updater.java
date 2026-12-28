package com.toni.wwe13;

import android.app.Activity;
import android.app.AlertDialog;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.job.JobInfo;
import android.app.job.JobScheduler;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageInstaller;
import android.net.Uri;
import android.os.Handler;
import android.os.Looper;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.LinearLayout;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;

/**
 * In-launcher updates: asks GitHub for the latest release of the project, and when it is newer than the installed app
 * downloads its .apk and hands it to Android's installer (the player confirms the install, as Android requires).
 * The game files, saves and settings stay; only the app is replaced.
 */
final class Updater {
    static final String REPO = "dzepdzep/wwe13-recomp-android";

    static final class Release {
        String tag, notes, apkUrl;
        long apkSize;
    }

    interface Found { void onFound(Release r); }
    interface Failed { void onFailed(String why); }

    static final String RELEASES = "https://github.com/" + REPO + "/releases/latest";
    private static final long AGAIN_MS = 10 * 60 * 1000;  // (GitHub answers 60 questions an hour per connection)
    private static final int JOB = 1, NOTIFICATION = 1;
    private static final String CHANNEL = "updates";

    private Updater() {}

    private static SharedPreferences prefs(Context c) { return c.getSharedPreferences("launcher", Context.MODE_PRIVATE); }

    static boolean enabled(Context c) { return prefs(c).getBoolean("check_updates", true); }

    /** The newer release an earlier check found, or null. */
    static Release known(Context c) {
        SharedPreferences p = prefs(c);
        Release r = new Release();
        r.tag = p.getString("update_tag", "");
        r.notes = p.getString("update_notes", "");
        r.apkUrl = p.getString("update_url", null);
        r.apkSize = p.getLong("update_size", 0);
        return r.apkUrl != null && isNewer(r.tag, currentVersion(c)) ? r : null;
    }

    /** Asks GitHub and remembers the answer; null: nothing newer. Not on the main thread. */
    private static Release ask(Context c) throws Exception {
        Release r = latest();
        SharedPreferences.Editor e = prefs(c).edit().putLong("update_checked", System.currentTimeMillis());
        if (r != null) e.putString("update_tag", r.tag).putString("update_notes", r.notes).putString("update_url", r.apkUrl)
                .putLong("update_size", r.apkSize);
        e.apply();
        return known(c);
    }

    /**
     * The launcher is on the screen: what is known already at once, then GitHub's answer (not more often than every 10
     * minutes). Calls back on the main thread; failed only when nothing newer is known.
     */
    static void autoCheck(Activity a, Found found, Failed failed) {
        if (!enabled(a)) return;
        final Release had = known(a);
        if (had != null) found.onFound(had);
        final long since = System.currentTimeMillis() - prefs(a).getLong("update_checked", 0);
        if (since >= 0 && since < AGAIN_MS) return;
        new Thread(() -> {
            Release r = null;
            String error = null;
            try {
                r = ask(a);
            } catch (Exception e) {
                error = why(e);
            }
            final Release fr = r;
            final String fe = error;
            new Handler(Looper.getMainLooper()).post(() -> {
                if (a.isFinishing() || a.isDestroyed()) return;
                if (fr != null && (had == null || !had.tag.equals(fr.tag))) found.onFound(fr);
                else if (fe != null && had == null) failed.onFailed(fe);
            });
        }).start();
    }

    /** "Check for updates now": always asks, and always says something. */
    static void checkNow(Activity a, Found found) {
        new Thread(() -> {
            Release r = null;
            String error = null;
            try {
                r = ask(a);
            } catch (Exception e) {
                error = why(e);
            }
            final Release fr = r;
            final String fe = error;
            new Handler(Looper.getMainLooper()).post(() -> {
                if (a.isFinishing() || a.isDestroyed()) return;
                if (fr != null) {
                    found.onFound(fr);
                    return;
                }
                AlertDialog.Builder b = new AlertDialog.Builder(a, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                        .setMessage(fe != null ? "Could not check for updates: " + fe
                                : "You have the latest version (" + currentVersion(a) + ").")
                        .setPositiveButton("OK", null);
                if (fe != null) b.setNeutralButton("Open the releases page", (d, w) -> openReleases(a));
                b.show();
            });
        }).start();
    }

    static void openReleases(Activity a) {
        try {
            a.startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(RELEASES)));
        } catch (Exception e) {
            new AlertDialog.Builder(a, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                    .setMessage("The newest version is at " + RELEASES).setPositiveButton("OK", null).show();
        }
    }

    private static String why(Exception e) {
        if (e instanceof java.io.IOException) return "no connection to GitHub.";
        return e.getMessage();
    }

    // ---- the notification: once per release, for players who start the game directly or have not opened it lately

    /** Not on the main thread. */
    static void checkAndNotify(Context c) {
        if (!enabled(c)) return;
        try {
            Release r = ask(c);
            if (r != null) notifyOnce(c, r);
        } catch (Exception e) {
            // (no connection: the next check will do)
        }
    }

    private static void notifyOnce(Context c, Release r) {
        NotificationManager nm = c.getSystemService(NotificationManager.class);
        if (!nm.areNotificationsEnabled() || r.tag.equals(prefs(c).getString("update_notified", ""))) return;
        nm.createNotificationChannel(new NotificationChannel(CHANNEL, "Updates", NotificationManager.IMPORTANCE_DEFAULT));
        Intent open = new Intent().setClassName(c, "com.toni.wwe13.SettingsAlias")  // (the launcher, not the game directly)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        nm.notify(NOTIFICATION, new Notification.Builder(c, CHANNEL)
                .setSmallIcon(android.R.drawable.stat_sys_download_done)
                .setContentTitle("WWE'13 " + r.tag + " is available")
                .setContentText("Tap to update. Your game files, saves and settings stay.")
                .setContentIntent(PendingIntent.getActivity(c, 0, open, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE))
                .setAutoCancel(true).build());
        prefs(c).edit().putString("update_notified", r.tag).apply();
    }

    /** The daily check, on or off as the player has set it. */
    static void schedule(Context c) {
        JobScheduler js = c.getSystemService(JobScheduler.class);
        if (!enabled(c)) {
            js.cancel(JOB);
        } else if (js.getPendingJob(JOB) == null) {  // (scheduling again would start its day anew)
            js.schedule(new JobInfo.Builder(JOB, new ComponentName(c, UpdateJob.class))
                    .setPeriodic(24L * 60 * 60 * 1000).setRequiredNetworkType(JobInfo.NETWORK_TYPE_ANY).build());
        }
        if (known(c) == null) c.getSystemService(NotificationManager.class).cancel(NOTIFICATION);
    }

    static String currentVersion(Context c) {
        try {
            return c.getPackageManager().getPackageInfo(c.getPackageName(), 0).versionName;
        } catch (Exception e) {
            return "0";
        }
    }

    private static Release latest() throws Exception {
        HttpURLConnection h = (HttpURLConnection) new URL("https://api.github.com/repos/" + REPO + "/releases/latest").openConnection();
        h.setRequestProperty("Accept", "application/vnd.github+json");
        h.setConnectTimeout(10000);
        h.setReadTimeout(15000);
        final int answer = h.getResponseCode();
        if (answer != 200) {  // (403 / 429: too many questions from this connection, often shared with others)
            h.disconnect();
            return latestByLink(answer);
        }
        String body;
        try (InputStream in = h.getInputStream()) {
            java.io.ByteArrayOutputStream bo = new java.io.ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) bo.write(buf, 0, n);
            body = bo.toString("UTF-8");
        }
        JSONObject j = new JSONObject(body);
        Release r = new Release();
        r.tag = j.optString("tag_name", "");
        r.notes = j.optString("body", "");
        JSONArray assets = j.optJSONArray("assets");
        for (int i = 0; assets != null && i < assets.length(); ++i) {
            JSONObject as = assets.getJSONObject(i);
            if (as.optString("name").endsWith(".apk")) {
                r.apkUrl = as.optString("browser_download_url");
                r.apkSize = as.optLong("size");
                break;
            }
        }
        return r.apkUrl == null ? null : r;
    }

    /** The releases page's own link to the newest one, which has no limit: .../releases/tag/v1.0.8 names it. */
    private static Release latestByLink(int answer) throws Exception {
        HttpURLConnection h = (HttpURLConnection) new URL(RELEASES).openConnection();
        h.setInstanceFollowRedirects(false);
        h.setRequestMethod("HEAD");
        h.setConnectTimeout(10000);
        h.setReadTimeout(15000);
        h.getResponseCode();
        Release r = fromLink(h.getHeaderField("Location"));
        h.disconnect();
        if (r == null) throw new Exception("GitHub answered " + answer + ".");
        return r;
    }

    static Release fromLink(String link) {
        int at = link == null ? -1 : link.indexOf("/releases/tag/");
        String tag = at < 0 ? "" : link.substring(at + 14);
        if (!tag.matches("v[0-9]+(\\.[0-9]+)+")) return null;
        Release r = new Release();
        r.tag = tag;
        r.notes = "";
        r.apkUrl = "https://github.com/" + REPO + "/releases/download/" + tag + "/wwe13-recomp-android-" + tag + ".apk";
        return r;
    }

    /**
     * "v1.0.10" > "1.0.9". A name with a tail is a test build of that version, older than the version itself:
     * "1.0.9" > "1.0.9-test27" > "1.0.8".
     */
    static boolean isNewer(String tag, String current) {
        String[] x = tag.trim().split("-", 2), y = current.trim().split("-", 2);
        String[] a = x[0].replaceAll("[^0-9.]", "").split("\\."), b = y[0].replaceAll("[^0-9.]", "").split("\\.");
        for (int i = 0; i < Math.max(a.length, b.length); ++i) {
            int p = i < a.length && !a[i].isEmpty() ? Integer.parseInt(a[i]) : 0;
            int q = i < b.length && !b[i].isEmpty() ? Integer.parseInt(b[i]) : 0;
            if (p != q) return p > q;
        }
        return x.length == 1 && y.length == 2;
    }

    /** Downloads the release's .apk with a progress dialog, then starts the install. */
    static void downloadAndInstall(Activity a, Release r) {
        LinearLayout box = new LinearLayout(a);
        box.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (20 * a.getResources().getDisplayMetrics().density);
        box.setPadding(pad, pad / 2, pad, 0);
        ProgressBar bar = new ProgressBar(a, null, android.R.attr.progressBarStyleHorizontal);
        bar.setMax(1000);
        TextView label = new TextView(a);
        box.addView(bar);
        box.addView(label);
        final boolean[] cancelled = {false};
        AlertDialog dialog = new AlertDialog.Builder(a, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Downloading " + r.tag).setView(box).setCancelable(false)
                .setNegativeButton("Cancel", (d, w) -> cancelled[0] = true).create();
        dialog.show();
        Handler ui = new Handler(Looper.getMainLooper());
        new Thread(() -> {
            File apk = new File(a.getCacheDir(), "update.apk");
            String error = null;
            try {
                HttpURLConnection h = (HttpURLConnection) new URL(r.apkUrl).openConnection();
                h.setConnectTimeout(15000);
                h.setReadTimeout(30000);
                long total = h.getContentLengthLong() > 0 ? h.getContentLengthLong() : r.apkSize, done = 0;
                try (InputStream in = h.getInputStream(); OutputStream out = new FileOutputStream(apk)) {
                    byte[] buf = new byte[1 << 16];
                    int n;
                    long lastUi = 0;
                    while ((n = in.read(buf)) > 0) {
                        if (cancelled[0]) throw new Exception("cancelled");
                        out.write(buf, 0, n);
                        done += n;
                        long now = System.currentTimeMillis();
                        if (now - lastUi > 200) {
                            lastUi = now;
                            final long d = done, t = total;
                            ui.post(() -> {
                                if (t > 0) bar.setProgress((int) (d * 1000 / t));
                                label.setText((d >> 20) + " / " + (t >> 20) + " MB");
                            });
                        }
                    }
                }
                if (total > 0 && done != total) throw new Exception("the download was incomplete");
            } catch (Exception e) {
                error = e.getMessage();
            }
            final String fe = error;
            ui.post(() -> {
                dialog.dismiss();
                if (fe != null) {
                    if (!cancelled[0]) {
                        new AlertDialog.Builder(a, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                                .setMessage("The update could not be downloaded: " + fe).setPositiveButton("OK", null).show();
                    }
                    return;
                }
                install(a, apk);
            });
        }).start();
    }

    /** Hands the .apk to Android's package installer; Android shows its own confirmation. */
    private static void install(Activity a, File apk) {
        try {
            PackageInstaller pi = a.getPackageManager().getPackageInstaller();
            PackageInstaller.SessionParams p = new PackageInstaller.SessionParams(PackageInstaller.SessionParams.MODE_FULL_INSTALL);
            p.setAppPackageName(a.getPackageName());
            int id = pi.createSession(p);
            try (PackageInstaller.Session s = pi.openSession(id)) {
                try (InputStream in = new FileInputStream(apk); OutputStream out = s.openWrite("update.apk", 0, apk.length())) {
                    byte[] buf = new byte[1 << 16];
                    int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                    s.fsync(out);
                }
                Intent back = new Intent(a, LauncherActivity.class).setAction(ACTION_INSTALL_STATUS)
                        .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP);
                PendingIntent pend = PendingIntent.getActivity(a, id, back,
                        PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_MUTABLE);
                s.commit(pend.getIntentSender());
            }
        } catch (Exception e) {
            new AlertDialog.Builder(a, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                    .setMessage("The update could not be installed: " + e.getMessage()).setPositiveButton("OK", null).show();
        }
    }

    static final String ACTION_INSTALL_STATUS = "com.toni.wwe13.INSTALL_STATUS";

    /** LauncherActivity.onNewIntent: Android asks for the player's confirmation through this intent. */
    static boolean handleStatus(Activity a, Intent intent) {
        if (intent == null || !ACTION_INSTALL_STATUS.equals(intent.getAction())) return false;
        int status = intent.getIntExtra(PackageInstaller.EXTRA_STATUS, PackageInstaller.STATUS_FAILURE);
        if (status == PackageInstaller.STATUS_PENDING_USER_ACTION) {
            Intent confirm = intent.getParcelableExtra(Intent.EXTRA_INTENT, Intent.class);
            if (confirm != null) a.startActivity(confirm);
        } else if (status != PackageInstaller.STATUS_SUCCESS) {
            String msg = intent.getStringExtra(PackageInstaller.EXTRA_STATUS_MESSAGE);
            new AlertDialog.Builder(a, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                    .setMessage("The update was not installed" + (msg != null ? ": " + msg : "."))
                    .setPositiveButton("OK", null).show();
        }
        return true;
    }
}
