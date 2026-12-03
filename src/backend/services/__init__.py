"""Backend services: dataset sessions, caches, calibration, labels, overlays and scans.

The package imports nothing itself, so a headless module (calibration_corners_io,
worker_limits) loads without the Qt-based services; import each service from its own module.
"""
