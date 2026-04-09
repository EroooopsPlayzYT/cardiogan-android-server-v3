[app]
title = CardioPPG Converter
package.name = cardioppg
package.domain = org.health
source.dir = app
source.include_exts = py,png,jpg,kv,atlas
version = 0.1
requirements = python3,kivy,urllib3,requests,certifi,idna,charset-normalizer
orientation = portrait
fullscreen = 0
android.archs = arm64-v8a, armeabi-v7a
android.allow_backup = True
android.permissions = INTERNET

[buildozer]
log_level = 2
warn_on_root = 1
