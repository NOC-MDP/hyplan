import csv
import json
import os
import sys
import tempfile
import warnings
from dataclasses import dataclass
from typing import Any, Optional
import inspect
import folium

warnings.filterwarnings("ignore", category=FutureWarning)

import geopandas as gpd
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar

from shapely.geometry import box, shape
from shapely.geometry.base import BaseGeometry

from PyQt6.QtCore import QDate, QObject, Qt, QThread, pyqtSignal, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

try:
    from PyQt6.QtWebEngineWidgets import QWebEngineView
    HAS_WEBENGINE = True
except ImportError:
    HAS_WEBENGINE = False

from hyplan import (
    AVIRIS3,
    Airport,
    KingAirB200,
    airports_within_radius,
    calculate_swath_widths,
    compute_flight_plan,
    generate_swath_polygon,
    greedy_optimize,
    initialize_data,
    map_flight_lines,
    plot_altitude_trajectory,
    plot_flight_plan,
    ureg,
)
from hyplan.sun import solar_position_increments, solar_threshold_times


# ---------------------------------------------------------------------------
# Catalog helpers for selectable sensors & aircraft
# ---------------------------------------------------------------------------
SENSOR_FACTORIES = {
    "AVIRIS-3": AVIRIS3,
}

AIRCRAFT_FACTORIES = {
    "Beechcraft King Air B200": KingAirB200,
}


def build_box_around_center(lat: float, lon: float, width_km: float, height_km: float) -> BaseGeometry:
    """Create an approximate lat/lon bounding polygon around (lat, lon) given width/height in km."""
    # 1 deg lat ≈ 111.32 km; 1 deg lon ≈ 111.32 * cos(lat) km
    import math
    d_lat = (height_km / 2.0) / 111.32
    cos_lat = max(math.cos(math.radians(lat)), 1e-4)
    d_lon = (width_km / 2.0) / (111.32 * cos_lat)
    return box(lon - d_lon, lat - d_lat, lon + d_lon, lat + d_lat)


# ---------------------------------------------------------------------------
# Data container for pipeline outputs
# ---------------------------------------------------------------------------
@dataclass
class CampaignState:
    sensor: Any = None
    aircraft: Any = None
    study_area: Optional[BaseGeometry] = None
    study_area_label: str = ""
    flight_lines: list = None
    swath_widths: Optional[dict] = None
    theoretical_swath_m: Optional[float] = None
    solar_times: Any = None
    solar_positions: Any = None
    nearby_airports: Any = None
    departure_airport: Optional[Airport] = None
    return_airport: Optional[Airport] = None
    refuel_airport: Optional[Airport] = None
    optimization_result: Optional[dict] = None
    flight_plan: Any = None
    folium_html_path: Optional[str] = None
    flight_sequence: Optional[list] = None


# ---------------------------------------------------------------------------
# Background worker so UI stays responsive during data/optimization steps
# ---------------------------------------------------------------------------
class PipelineWorker(QObject):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            res = self.fn(*self.args, **self.kwargs)
            self.finished.emit(res)
        except Exception as exc:
            self.error.emit(str(exc))


# ---------------------------------------------------------------------------
# Embedded Matplotlib Widget
# ---------------------------------------------------------------------------
class PlotPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)

        self.figure, self.ax = plt.subplots(figsize=(8, 5))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)

        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

    def clear(self):
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)
        self.canvas.draw()

    def set_figure(self, fig: plt.Figure):
        old_fig = self.figure
        self.figure = fig
        self.canvas.figure = fig
        self.canvas.setParent(None)
        self.toolbar.setParent(None)

        layout = self.layout()
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)
        self.canvas.draw()

        if old_fig is not fig:
            plt.close(old_fig)


# ---------------------------------------------------------------------------
# Main PyQt Application Window
# ---------------------------------------------------------------------------
class HyPlanWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("HyPlan Airborne Campaign Planner (PyQt6)")
        self.resize(1380, 900)

        self.state = CampaignState()
        self._thread: Optional[QThread] = None
        self._worker: Optional[PipelineWorker] = None

        self._init_ui()
        self._load_default_study_area()
        self._refresh_platform_summary()
        self._run_full_pipeline()

    # -----------------------------------------------------------------------
    # UI Construction
    # -----------------------------------------------------------------------
    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        left_panel = self._build_config_panel()
        right_panel = self._build_results_panel()

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([430, 950])

        self.statusBar().showMessage("Ready")

    def _build_config_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(8)

        # 1. Instrument & Aircraft
        grp_plat = QGroupBox("1. Instrument & Aircraft")
        form_plat = QFormLayout(grp_plat)

        self.combo_sensor = QComboBox()
        self.combo_sensor.addItems(list(SENSOR_FACTORIES.keys()))
        self.combo_sensor.currentTextChanged.connect(self._on_platform_changed)

        self.combo_aircraft = QComboBox()
        self.combo_aircraft.addItems(list(AIRCRAFT_FACTORIES.keys()))
        self.combo_aircraft.currentTextChanged.connect(self._on_platform_changed)

        self.lbl_platform_info = QLabel()
        self.lbl_platform_info.setWordWrap(True)
        self.lbl_platform_info.setStyleSheet("font-family: monospace; font-size: 11px;")

        form_plat.addRow("Instrument:", self.combo_sensor)
        form_plat.addRow("Aircraft:", self.combo_aircraft)
        form_plat.addRow(self.lbl_platform_info)
        layout.addWidget(grp_plat)

        # 2. Study Area Selection
        grp_area = QGroupBox("2. Study Area Selection")
        grid_area = QGridLayout(grp_area)

        self.txt_geojson_path = QLineEdit()
        self.txt_geojson_path.setPlaceholderText("Path to GeoJSON / Shapefile...")
        btn_browse = QPushButton("Browse...")
        btn_browse.clicked.connect(self._browse_area_file)

        self.btn_load_file = QPushButton("Load File")
        self.btn_load_file.clicked.connect(self._load_area_from_file)

        self.spin_lat = QDoubleSpinBox()
        self.spin_lat.setRange(-90.0, 90.0)
        self.spin_lat.setDecimals(4)
        self.spin_lat.setValue(33.3821)

        self.spin_lon = QDoubleSpinBox()
        self.spin_lon.setRange(-180.0, 180.0)
        self.spin_lon.setDecimals(4)
        self.spin_lon.setValue(-118.4332)

        self.spin_box_w = QDoubleSpinBox()
        self.spin_box_w.setRange(1.0, 1000.0)
        self.spin_box_w.setValue(35.0)
        self.spin_box_w.setSuffix(" km")

        self.spin_box_h = QDoubleSpinBox()
        self.spin_box_h.setRange(1.0, 1000.0)
        self.spin_box_h.setValue(20.0)
        self.spin_box_h.setSuffix(" km")

        self.btn_use_box = QPushButton("Use Lat/Lon Box")
        self.btn_use_box.clicked.connect(self._load_area_from_box)

        self.lbl_area_info = QLabel("No area loaded.")
        self.lbl_area_info.setWordWrap(True)

        grid_area.addWidget(self.txt_geojson_path, 0, 0, 1, 2)
        grid_area.addWidget(btn_browse, 0, 2)
        grid_area.addWidget(self.btn_load_file, 1, 0, 1, 3)
        grid_area.addWidget(QLabel("Lat:"), 2, 0)
        grid_area.addWidget(self.spin_lat, 2, 1, 1, 2)
        grid_area.addWidget(QLabel("Lon:"), 3, 0)
        grid_area.addWidget(self.spin_lon, 3, 1, 1, 2)
        grid_area.addWidget(QLabel("Width:"), 4, 0)
        grid_area.addWidget(self.spin_box_w, 4, 1, 1, 2)
        grid_area.addWidget(QLabel("Height:"), 5, 0)
        grid_area.addWidget(self.spin_box_h, 5, 1, 1, 2)
        grid_area.addWidget(self.btn_use_box, 6, 0, 1, 3)
        grid_area.addWidget(self.lbl_area_info, 7, 0, 1, 3)
        layout.addWidget(grp_area)

        # 3. Flight Lines
        grp_lines = QGroupBox("3. Flight Lines")
        form_lines = QFormLayout(grp_lines)

        self.spin_altitude_ft = QSpinBox()
        self.spin_altitude_ft.setRange(1000, 60000)
        self.spin_altitude_ft.setSingleStep(1000)
        self.spin_altitude_ft.setValue(20000)
        self.spin_altitude_ft.setSuffix(" ft")

        self.spin_overlap = QDoubleSpinBox()
        self.spin_overlap.setRange(0.0, 90.0)
        self.spin_overlap.setSingleStep(5.0)
        self.spin_overlap.setValue(20.0)
        self.spin_overlap.setSuffix(" %")

        self.txt_box_name = QLineEdit("SRI")
        self.chk_alternate = QCheckBox("Alternate line direction")
        self.chk_alternate.setChecked(True)
        self.chk_clip = QCheckBox("Clip lines to polygon")
        self.chk_clip.setChecked(False)

        form_lines.addRow("Altitude MSL:", self.spin_altitude_ft)
        form_lines.addRow("Swath Overlap:", self.spin_overlap)
        form_lines.addRow("Box Name:", self.txt_box_name)
        form_lines.addRow(self.chk_alternate)
        form_lines.addRow(self.chk_clip)
        layout.addWidget(grp_lines)

        # 4. Solar Illumination
        grp_solar = QGroupBox("4. Solar Illumination")
        form_solar = QFormLayout(grp_solar)

        self.date_start = QDateEdit(QDate(2025, 6, 15))
        self.date_start.setCalendarPopup(True)
        self.date_start.setDisplayFormat("yyyy-MM-dd")

        self.date_end = QDateEdit(QDate(2025, 6, 20))
        self.date_end.setCalendarPopup(True)
        self.date_end.setDisplayFormat("yyyy-MM-dd")

        self.date_detail = QDateEdit(QDate(2025, 6, 15))
        self.date_detail.setCalendarPopup(True)
        self.date_detail.setDisplayFormat("yyyy-MM-dd")

        self.spin_tz = QDoubleSpinBox()
        self.spin_tz.setRange(-14.0, 14.0)
        self.spin_tz.setSingleStep(1.0)
        self.spin_tz.setValue(-7.0)

        self.txt_thresholds = QLineEdit("30, 50")
        self.spin_min_elev = QDoubleSpinBox()
        self.spin_min_elev.setRange(0.0, 90.0)
        self.spin_min_elev.setValue(20.0)
        self.spin_min_elev.setSuffix("°")

        self.txt_increment = QLineEdit("30min")

        form_solar.addRow("Start Date:", self.date_start)
        form_solar.addRow("End Date:", self.date_end)
        form_solar.addRow("Detail Date:", self.date_detail)
        form_solar.addRow("UTC Offset (hrs):", self.spin_tz)
        form_solar.addRow("Thresholds (deg):", self.txt_thresholds)
        form_solar.addRow("Min Elevation:", self.spin_min_elev)
        form_solar.addRow("Increment:", self.txt_increment)
        layout.addWidget(grp_solar)

        # 5. Airports & Optimization
        grp_opt = QGroupBox("5. Airports & Sequence Optimization")
        form_opt = QFormLayout(grp_opt)

        self.txt_countries = QLineEdit("US")
        self.spin_radius = QDoubleSpinBox()
        self.spin_radius.setRange(5.0, 1000.0)
        self.spin_radius.setValue(150.0)
        self.spin_radius.setSuffix(" km")

        self.txt_dep_icao = QLineEdit("KSBA")
        self.txt_ret_icao = QLineEdit("KSBA")
        self.txt_refuel_icao = QLineEdit("KOXR")

        self.spin_endurance = QDoubleSpinBox()
        self.spin_endurance.setRange(0.5, 24.0)
        self.spin_endurance.setSingleStep(0.5)
        self.spin_endurance.setValue(4.5)
        self.spin_endurance.setSuffix(" hrs")

        self.spin_daily_hrs = QDoubleSpinBox()
        self.spin_daily_hrs.setRange(1.0, 24.0)
        self.spin_daily_hrs.setSingleStep(0.5)
        self.spin_daily_hrs.setValue(8.0)
        self.spin_daily_hrs.setSuffix(" hrs")

        self.spin_max_days = QSpinBox()
        self.spin_max_days.setRange(1, 30)
        self.spin_max_days.setValue(3)

        form_opt.addRow("Countries (CSV):", self.txt_countries)
        form_opt.addRow("Search Radius:", self.spin_radius)
        form_opt.addRow("Departure ICAO:", self.txt_dep_icao)
        form_opt.addRow("Return ICAO:", self.txt_ret_icao)
        form_opt.addRow("Refuel ICAO:", self.txt_refuel_icao)
        form_opt.addRow("Max Endurance:", self.spin_endurance)
        form_opt.addRow("Max Daily Time:", self.spin_daily_hrs)
        form_opt.addRow("Max Days:", self.spin_max_days)
        layout.addWidget(grp_opt)

        # Action Buttons
        btn_row = QHBoxLayout()
        self.btn_run = QPushButton("Run Campaign Plan")
        self.btn_run.setStyleSheet("font-weight: bold; padding: 6px;")
        self.btn_run.clicked.connect(self._run_full_pipeline)

        self.btn_export = QPushButton("Export Plan CSV")
        self.btn_export.clicked.connect(self._export_flight_plan_csv)

        btn_row.addWidget(self.btn_run)
        btn_row.addWidget(self.btn_export)
        layout.addLayout(btn_row)

        layout.addStretch()
        scroll.setWidget(container)
        return scroll

    def _copy_folium_path(self):
        if self.state.folium_html_path:
            QApplication.clipboard().setText(self.state.folium_html_path)
            self.statusBar().showMessage("Copied map path to clipboard")

    def _open_folium_in_browser(self):
        if self.state.folium_html_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.state.folium_html_path))

    def _on_web_load_finished(self, ok: bool):
        if not ok:
            self.statusBar().showMessage(
                "Embedded web view could not load map; click 'Open in Browser'."
            )


    def _generate_folium_map(self):
        if not self.state.flight_lines:
            QMessageBox.information(
                self, "No Flight Lines", "Generate flight lines before creating a map."
            )
            return
        try:
            fmap = map_flight_lines(self.state.flight_lines)

            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
                attr="Esri",
                name="Esri World Street Map",
                max_zoom=19,
                overlay=False,
                control=True,
            ).add_to(fmap)

            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                attr="Esri",
                name="Esri World Imagery",
                max_zoom=19,
                overlay=False,
                control=True,
            ).add_to(fmap)

            folium.LayerControl().add_to(fmap)

            tmp_fd, tmp_path = tempfile.mkstemp(suffix=".html", prefix="hyplan_map_")
            os.close(tmp_fd)
            fmap.save(tmp_path)

            self.state.folium_html_path = tmp_path
            self.lbl_map_status.setText(tmp_path)
            self.btn_copy_map_path.setEnabled(True)
            self.btn_open_browser.setEnabled(True)

            if HAS_WEBENGINE:
                self.web_view.setUrl(QUrl.fromLocalFile(tmp_path))
            else:
                self.txt_map_fallback.setPlainText(
                    f"Interactive map saved to:\n{tmp_path}\n\n"
                    "Click 'Open in Browser' or 'Copy Path'."
                )
        except Exception as exc:
            QMessageBox.critical(self, "Folium Map Error", str(exc))

    def _build_results_panel(self) -> QWidget:
        self.tabs = QTabWidget()

        # Tab 1: Overview, Altitude GSD Table, Swath & Airports
        tab_overview = QWidget()
        lay_ov = QVBoxLayout(tab_overview)

        self.txt_summary = QTextEdit()
        self.txt_summary.setReadOnly(True)
        self.txt_summary.setMaximumHeight(190)
        self.txt_summary.setStyleSheet("font-family: monospace;")

        h_tables = QHBoxLayout()

        v_alt = QVBoxLayout()
        v_alt.addWidget(QLabel("<b>GSD & Swath by Altitude</b>"))
        self.tbl_altitude = QTableWidget(0, 3)
        self.tbl_altitude.setHorizontalHeaderLabels(["Altitude (ft)", "GSD (m)", "Swath (km)"])
        v_alt.addWidget(self.tbl_altitude)

        v_air = QVBoxLayout()
        v_air.addWidget(QLabel("<b>Nearby Airports</b>"))
        self.tbl_airports = QTableWidget(0, 4)
        self.tbl_airports.setHorizontalHeaderLabels(["ICAO", "Name", "Municipality", "Dist (km)"])
        self.tbl_airports.cellDoubleClicked.connect(self._on_airport_row_double_clicked)
        v_air.addWidget(self.tbl_airports)

        h_tables.addLayout(v_alt, 1)
        h_tables.addLayout(v_air, 2)

        lay_ov.addWidget(self.txt_summary)
        lay_ov.addLayout(h_tables)
        self.tabs.addTab(tab_overview, "Overview & Airports")

        # Tab 2: Optimization & Flight Plan Table
        tab_plan = QWidget()
        lay_plan = QVBoxLayout(tab_plan)

        self.txt_opt_stats = QTextEdit()
        self.txt_opt_stats.setReadOnly(True)
        self.txt_opt_stats.setMaximumHeight(165)
        self.txt_opt_stats.setStyleSheet("font-family: monospace;")

        self.tbl_plan = QTableWidget(0, 4)
        self.tbl_plan.setHorizontalHeaderLabels(["Segment Type", "Segment Name", "Distance", "Time to Segment"])

        lay_plan.addWidget(self.txt_opt_stats)
        lay_plan.addWidget(self.tbl_plan)
        self.tabs.addTab(tab_plan, "Flight Plan")

        # Tab 3: Solar Illumination
        tab_solar = QWidget()
        lay_solar = QVBoxLayout(tab_solar)

        lay_solar.addWidget(QLabel("<b>Solar Threshold Times</b>"))
        self.tbl_solar_times = QTableWidget(0, 0)
        lay_solar.addWidget(self.tbl_solar_times, 1)

        lay_solar.addWidget(QLabel("<b>Solar Position Increments</b>"))
        self.tbl_solar_pos = QTableWidget(0, 0)
        lay_solar.addWidget(self.tbl_solar_pos, 2)

        self.tabs.addTab(tab_solar, "Solar Illumination")

        # Tab 4: Static Plots (Study Area + Swaths, Flight Plan Map, Altitude Trajectory)
        tab_plots = QWidget()
        lay_plots = QVBoxLayout(tab_plots)

        plot_btn_bar = QHBoxLayout()
        self.btn_plot_swaths = QPushButton("Area & Swath Coverage")
        self.btn_plot_swaths.clicked.connect(self._render_swath_plot)
        self.btn_plot_route = QPushButton("Flight Plan Map")
        self.btn_plot_route.clicked.connect(self._render_flight_plan_plot)
        self.btn_plot_alt = QPushButton("Altitude Trajectory")
        self.btn_plot_alt.clicked.connect(self._render_altitude_plot)

        plot_btn_bar.addWidget(self.btn_plot_swaths)
        plot_btn_bar.addWidget(self.btn_plot_route)
        plot_btn_bar.addWidget(self.btn_plot_alt)
        plot_btn_bar.addStretch()

        self.plot_panel = PlotPanel()
        lay_plots.addLayout(plot_btn_bar)
        lay_plots.addWidget(self.plot_panel)
        self.tabs.addTab(tab_plots, "Static Plots")

        # Tab 5: Interactive Folium Map
        tab_map = QWidget()
        lay_map = QVBoxLayout(tab_map)

        map_bar = QHBoxLayout()
        self.btn_gen_map = QPushButton("Generate Interactive Map (Folium)")
        self.btn_gen_map.clicked.connect(self._generate_folium_map)

        self.btn_copy_map_path = QPushButton("Copy Path")
        self.btn_copy_map_path.clicked.connect(self._copy_folium_path)
        self.btn_copy_map_path.setEnabled(False)

        self.btn_open_browser = QPushButton("Open in Browser")
        self.btn_open_browser.clicked.connect(self._open_folium_in_browser)
        self.btn_open_browser.setEnabled(False)

        self.lbl_map_status = QLabel("")
        self.lbl_map_status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        map_bar.addWidget(self.btn_gen_map)
        map_bar.addWidget(self.btn_copy_map_path)
        map_bar.addWidget(self.btn_open_browser)
        map_bar.addWidget(self.lbl_map_status)
        map_bar.addStretch()
        lay_map.addLayout(map_bar)

        if HAS_WEBENGINE:
            self.web_view = QWebEngineView()
            self.web_view.loadFinished.connect(self._on_web_load_finished)
            lay_map.addWidget(self.web_view)
        else:
            self.txt_map_fallback = QTextEdit()
            self.txt_map_fallback.setReadOnly(True)
            self.txt_map_fallback.setPlainText(
                "PyQt6.QtWebEngineWidgets is not installed in this environment.\n"
                "Generate the map and use 'Copy Path' or 'Open in Browser'."
            )
            lay_map.addWidget(self.txt_map_fallback)

        self.tabs.addTab(tab_map, "Interactive Map")

        return self.tabs

    # -----------------------------------------------------------------------
    # Study area & platform actions
    # -----------------------------------------------------------------------
    def _get_sensor(self):
        return SENSOR_FACTORIES[self.combo_sensor.currentText()]()

    def _get_aircraft(self):
        return AIRCRAFT_FACTORIES[self.combo_aircraft.currentText()]()

    def _on_platform_changed(self):
        self._refresh_platform_summary()
        self._populate_altitude_table()

    def _refresh_platform_summary(self):
        sensor = self._get_sensor()
        aircraft = self._get_aircraft()
        cruise = aircraft.cruise_speed_at(aircraft.service_ceiling * 0.75).to(ureg.knot)
        self.lbl_platform_info.setText(
            f"Sensor:   {sensor.name} (FOV {sensor.fov}°, {sensor.across_track_pixels} px, {sensor.frame_rate})\n"
            f"Aircraft: {aircraft.aircraft_type} (Cruise {cruise:.1f}, Ceiling {aircraft.service_ceiling})"
        )

    def _populate_altitude_table(self):
        sensor = self._get_sensor()
        alts = [5000, 10000, 15000, 20000, 25000]
        self.tbl_altitude.setRowCount(len(alts))
        for r, alt_ft in enumerate(alts):
            alt_q = ureg.Quantity(alt_ft, "feet")
            gsd = sensor.ground_sample_distance(alt_q).to(ureg.meter).magnitude
            swath = sensor.swath_width(alt_q).to(ureg.kilometer).magnitude
            self.tbl_altitude.setItem(r, 0, QTableWidgetItem(f"{alt_ft}"))
            self.tbl_altitude.setItem(r, 1, QTableWidgetItem(f"{gsd:.2f}"))
            self.tbl_altitude.setItem(r, 2, QTableWidgetItem(f"{swath:.2f}"))
        self.tbl_altitude.resizeColumnsToContents()

    def _load_default_study_area(self):
        default_path = os.path.join(os.path.dirname(__file__), "../notebooks/exampledata/catalina.geojson")
        norm_path = os.path.normpath(default_path)
        self.txt_geojson_path.setText(norm_path)
        if os.path.exists(norm_path):
            self._load_polygon_geojson(norm_path)
        else:
            self._load_area_from_box()

    def _browse_area_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Study Area File",
            self.txt_geojson_path.text() or os.getcwd(),
            "Vector Maps (*.geojson *.json *.shp *.gpkg);;All Files (*)",
        )
        if path:
            self.txt_geojson_path.setText(path)
            self._load_area_from_file()

    def _load_area_from_file(self):
        path = self.txt_geojson_path.text().strip()
        if not path or not os.path.exists(path):
            QMessageBox.warning(self, "File Not Found", f"Could not find study area file:\n{path}")
            return
        try:
            if path.lower().endswith((".geojson", ".json")):
                self._load_polygon_geojson(path)
            else:
                gdf = gpd.read_file(path)
                geom = gdf.geometry.iloc[0]
                self._set_study_area(geom, os.path.basename(path))
            self._run_full_pipeline()
        except Exception as exc:
            QMessageBox.critical(self, "Error Loading Study Area", str(exc))

    def _load_polygon_geojson(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            gj = json.load(f)
        geom = shape(gj["features"][0]["geometry"])
        self._set_study_area(geom, os.path.basename(path))

    def _load_area_from_box(self):
        lat = self.spin_lat.value()
        lon = self.spin_lon.value()
        w = self.spin_box_w.value()
        h = self.spin_box_h.value()
        geom = build_box_around_center(lat, lon, w, h)
        self._set_study_area(geom, f"Box ({w:.0f}x{h:.0f} km @ {lat:.4f}, {lon:.4f})")
        if self.state.sensor is not None:
            self._run_full_pipeline()

    def _set_study_area(self, geom: BaseGeometry, label: str):
        self.state.study_area = geom
        self.state.study_area_label = label
        c = geom.centroid
        self.spin_lat.blockSignals(True)
        self.spin_lon.blockSignals(True)
        self.spin_lat.setValue(round(c.y, 4))
        self.spin_lon.setValue(round(c.x, 4))
        self.spin_lat.blockSignals(False)
        self.spin_lon.blockSignals(False)

        b = geom.bounds
        self.lbl_area_info.setText(
            f"<b>Source:</b> {label}<br>"
            f"<b>Centroid:</b> {c.y:.4f}°N, {c.x:.4f}°W<br>"
            f"<b>Bounds:</b> ({b[0]:.4f}, {b[1]:.4f}, {b[2]:.4f}, {b[3]:.4f})"
        )

    def _on_airport_row_double_clicked(self, row: int, _col: int):
        icao_item = self.tbl_airports.item(row, 0)
        if icao_item:
            self.txt_dep_icao.setText(icao_item.text())
            self.txt_ret_icao.setText(icao_item.text())
            self.statusBar().showMessage(f"Selected {icao_item.text()} as departure/return airport")

    # -----------------------------------------------------------------------
    # Pipeline execution
    # -----------------------------------------------------------------------
    def _collect_params(self) -> dict:
        thresholds = [
            float(x.strip())
            for x in self.txt_thresholds.text().split(",")
            if x.strip()
        ]
        if not thresholds:
            thresholds = [30.0, 50.0]

        countries = [
            c.strip()
            for c in self.txt_countries.text().split(",")
            if c.strip()
        ]
        if not countries:
            countries = ["US"]

        return {
            "sensor_name": self.combo_sensor.currentText(),
            "aircraft_name": self.combo_aircraft.currentText(),
            "study_area": self.state.study_area,
            "study_area_label": self.state.study_area_label,
            "altitude_ft": self.spin_altitude_ft.value(),
            "overlap": self.spin_overlap.value(),
            "box_name": self.txt_box_name.text().strip() or "SRI",
            "alternate_direction": self.chk_alternate.isChecked(),
            "clip_to_polygon": self.chk_clip.isChecked(),
            "start_date": self.date_start.date().toString("yyyy-MM-dd"),
            "end_date": self.date_end.date().toString("yyyy-MM-dd"),
            "detail_date": self.date_detail.date().toString("yyyy-MM-dd"),
            "tz_offset": self.spin_tz.value(),
            "thresholds": thresholds,
            "min_elevation": self.spin_min_elev.value(),
            "increment": self.txt_increment.text().strip() or "30min",
            "countries": countries,
            "radius_km": self.spin_radius.value(),
            "dep_icao": self.txt_dep_icao.text().strip().upper() or "KSBA",
            "ret_icao": self.txt_ret_icao.text().strip().upper() or "KSBA",
            "refuel_icao": self.txt_refuel_icao.text().strip().upper() or "KOXR",
            "max_endurance": self.spin_endurance.value(),
            "max_daily_flight_time": self.spin_daily_hrs.value(),
            "max_days": self.spin_max_days.value(),
        }

    def _compute_campaign(self, p: dict) -> CampaignState:
        sensor = SENSOR_FACTORIES[p["sensor_name"]]()
        aircraft = AIRCRAFT_FACTORIES[p["aircraft_name"]]()
        study_area = p["study_area"]
        centroid = study_area.centroid

        flight_altitude = ureg.Quantity(p["altitude_ft"], "feet")

        from hyplan import box_around_polygon
        flight_lines = box_around_polygon(
            instrument=sensor,
            altitude_msl=flight_altitude,
            polygon=study_area,
            box_name=p["box_name"],
            overlap=p["overlap"],
            alternate_direction=p["alternate_direction"],
            clip_to_polygon=p["clip_to_polygon"],
        )

        swath_widths = None
        theoretical_swath_m = sensor.swath_width(flight_altitude).to(ureg.meter).magnitude
        if flight_lines:
            swath_poly = generate_swath_polygon(flight_lines[0], sensor)
            swath_widths = calculate_swath_widths(swath_poly)

        solar_times = solar_threshold_times(
            latitude=centroid.y,
            longitude=centroid.x,
            start_date=p["start_date"],
            end_date=p["end_date"],
            thresholds=p["thresholds"],
            timezone_offset=p["tz_offset"],
        )

        solar_positions = solar_position_increments(
            latitude=centroid.y,
            longitude=centroid.x,
            date=p["detail_date"],
            min_elevation=p["min_elevation"],
            timezone_offset=p["tz_offset"],
            increment=p["increment"],
        )

        initialize_data(countries=p["countries"])
        nearby = airports_within_radius(
            centroid.y,
            centroid.x,
            radius=p["radius_km"],
            unit="kilometers",
            return_details=True,
        )
        if nearby is not None and "distance_m" in nearby.columns:
            nearby = nearby.copy()
            nearby["distance_km"] = nearby["distance_m"] / 1000.0

        dep_airport = Airport(p["dep_icao"])
        ret_airport = Airport(p["ret_icao"])
        refuel_airport = Airport(p["refuel_icao"]) if p["refuel_icao"] else None
        airports = [dep_airport] + ([refuel_airport] if refuel_airport else [])

        opt_result = greedy_optimize(
            aircraft=aircraft,
            flight_lines=flight_lines,
            airports=airports,
            takeoff_airport=dep_airport,
            return_airport=ret_airport,
            max_endurance=p["max_endurance"],
            max_daily_flight_time=p["max_daily_flight_time"],
            max_days=p["max_days"],
        )

        plan = compute_flight_plan(
            aircraft=aircraft,
            flight_sequence=opt_result["flight_sequence"],
            takeoff_airport=dep_airport,
            return_airport=ret_airport,
        )

        return CampaignState(
            sensor=sensor,
            aircraft=aircraft,
            study_area=study_area,
            study_area_label=p["study_area_label"],
            flight_lines=flight_lines,
            swath_widths=swath_widths,
            theoretical_swath_m=theoretical_swath_m,
            solar_times=solar_times,
            solar_positions=solar_positions,
            nearby_airports=nearby,
            departure_airport=dep_airport,
            return_airport=ret_airport,
            refuel_airport=refuel_airport,
            optimization_result=opt_result,
            flight_plan=plan,
            flight_sequence=opt_result["flight_sequence"]
        )

    def _run_full_pipeline(self):
        if self.state.study_area is None:
            return
        if self._thread is not None and self._thread.isRunning():
            return

        self.btn_run.setEnabled(False)
        self.statusBar().showMessage("Computing campaign plan...")

        params = self._collect_params()
        self._thread = QThread()
        self._worker = PipelineWorker(self._compute_campaign, params)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_pipeline_finished)
        self._worker.error.connect(self._on_pipeline_error)
        self._worker.finished.connect(self._thread.quit)
        self._worker.error.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_thread)

        self._thread.start()

    def _cleanup_thread(self):
        self._thread = None
        self._worker = None
        self.btn_run.setEnabled(True)

    def _on_pipeline_error(self, msg: str):
        self.btn_run.setEnabled(True)
        self.statusBar().showMessage("Error computing campaign plan")
        QMessageBox.critical(self, "Campaign Error", msg)

    def _on_pipeline_finished(self, new_state: CampaignState):
        self.state = new_state
        self._populate_altitude_table()
        self._update_overview_tab()
        self._update_plan_tab()
        self._update_solar_tab()
        self._render_swath_plot()
        self.statusBar().showMessage(
            f"Done: {len(self.state.flight_lines)} flight lines, "
            f"{len(self.state.flight_plan)} plan segments."
        )

    # -----------------------------------------------------------------------
    # UI tab updaters
    # -----------------------------------------------------------------------
    def _update_overview_tab(self):
        s = self.state
        c = s.study_area.centroid
        lines_summary = "\n".join(
            f"  {fl.site_name}: length={fl.length.to(ureg.kilometer):.1f}, azimuth={fl.az12.magnitude:.1f}°"
            for fl in s.flight_lines
        )
        swath_txt = ""
        if s.swath_widths:
            swath_txt = (
                f"\nSwath ({s.flight_lines[0].site_name}): "
                f"min={s.swath_widths['min_width']:.0f} m, "
                f"mean={s.swath_widths['mean_width']:.0f} m, "
                f"max={s.swath_widths['max_width']:.0f} m "
                f"(theoretical: {s.theoretical_swath_m:.0f} m)"
            )

        self.txt_summary.setPlainText(
            f"Study Area: {s.study_area_label} | Centroid: {c.y:.4f}°N, {c.x:.4f}°W\n"
            f"Generated {len(s.flight_lines)} flight lines at {self.spin_altitude_ft.value()} ft "
            f"(overlap={self.spin_overlap.value()}%, alt_dir={self.chk_alternate.isChecked()}):\n"
            f"{lines_summary}{swath_txt}"
        )

        df = s.nearby_airports
        if df is not None and not df.empty:
            self.tbl_airports.setRowCount(len(df))
            for r, (_, row) in enumerate(df.iterrows()):
                self.tbl_airports.setItem(r, 0, QTableWidgetItem(str(row.get("icao_code", ""))))
                self.tbl_airports.setItem(r, 1, QTableWidgetItem(str(row.get("name", ""))))
                self.tbl_airports.setItem(r, 2, QTableWidgetItem(str(row.get("municipality", ""))))
                dist_val = row.get("distance_km", 0.0)
                self.tbl_airports.setItem(r, 3, QTableWidgetItem(f"{float(dist_val):.2f}"))
            self.tbl_airports.resizeColumnsToContents()
        else:
            self.tbl_airports.setRowCount(0)

    def _update_plan_tab(self):
        opt = self.state.optimization_result or {}
        plan = self.state.flight_plan

        daily_lines = "\n".join(
            f"    Day {i}: {dt:.2f} hours"
            for i, dt in enumerate(opt.get("daily_times", []), 1)
        )
        route_str = " → ".join(opt.get("route", []))

        stats_str = ""
        if plan is not None and not plan.empty:
            total_distance = plan["distance"].sum()
            total_time = plan["time_to_segment"].sum()
            data_segs = plan[plan["segment_type"] == "flight_line"]
            data_distance = data_segs["distance"].sum()
            data_time = data_segs["time_to_segment"].sum()
            frac = (data_time / total_time * 100.0) if total_time else 0.0
            stats_str = (
                f"\nTotal distance:      {total_distance:.1f} nmi\n"
                f"Total flight time:   {total_time:.1f} min\n"
                f"Data collection:     {data_distance:.1f} nmi ({data_time:.1f} min)\n"
                f"Collection fraction: {frac:.1f}%"
            )

        self.txt_opt_stats.setPlainText(
            f"Optimization: {opt.get('lines_covered', 0)}/{len(self.state.flight_lines or [])} lines covered | "
            f"Total time: {opt.get('total_time', 0.0):.2f} hrs | "
            f"Days used: {opt.get('days_used', 0)} | "
            f"Refuel stops: {opt.get('refuel_stops', [])}\n"
            f"{daily_lines}\n"
            f"Route: {route_str}"
            f"{stats_str}"
        )

        if plan is not None and not plan.empty:
            cols = ["segment_type", "segment_name", "distance", "time_to_segment"]
            self.tbl_plan.setRowCount(len(plan))
            for r, (_, row) in enumerate(plan.iterrows()):
                self.tbl_plan.setItem(r, 0, QTableWidgetItem(str(row[cols[0]])))
                self.tbl_plan.setItem(r, 1, QTableWidgetItem(str(row[cols[1]])))
                self.tbl_plan.setItem(r, 2, QTableWidgetItem(f"{float(row[cols[2]]):.4f}"))
                self.tbl_plan.setItem(r, 3, QTableWidgetItem(f"{float(row[cols[3]]):.4f}"))
            self.tbl_plan.resizeColumnsToContents()
        else:
            self.tbl_plan.setRowCount(0)

    def _populate_dataframe_table(self, table: QTableWidget, df: Any):
        if df is None or getattr(df, "empty", True):
            table.setRowCount(0)
            table.setColumnCount(0)
            return
        cols = list(df.columns)
        table.setColumnCount(len(cols))
        table.setHorizontalHeaderLabels(cols)
        table.setRowCount(len(df))
        for r, (_, row) in enumerate(df.iterrows()):
            for c, col in enumerate(cols):
                val = row[col]
                txt = f"{val:.4f}" if isinstance(val, float) else str(val)
                table.setItem(r, c, QTableWidgetItem(txt))
        table.resizeColumnsToContents()

    def _update_solar_tab(self):
        self._populate_dataframe_table(self.tbl_solar_times, self.state.solar_times)
        self._populate_dataframe_table(self.tbl_solar_pos, self.state.solar_positions)

    # -----------------------------------------------------------------------
    # Plotting & Folium Map
    # -----------------------------------------------------------------------
    def _render_swath_plot(self):
        if self.state.study_area is None:
            return
        fig, ax = plt.subplots(figsize=(9, 5.5))
        gpd.GeoSeries([self.state.study_area]).plot(
            ax=ax, alpha=0.2, edgecolor="black", color="lightgreen"
        )
        for fl in self.state.flight_lines or []:
            swath = generate_swath_polygon(fl, self.state.sensor)
            gpd.GeoSeries([swath]).plot(
                ax=ax, alpha=0.15, color="blue", edgecolor="steelblue", linewidth=0.5
            )
            x, y = fl.geometry.xy
            ax.plot(x, y, "b-", linewidth=1.5, alpha=0.7)
            ax.annotate(fl.site_name, xy=(x[0], y[0]), fontsize=7, color="navy")

        ax.set_title(
            f"Flight Lines and Swath Coverage — {self.state.study_area_label} "
            f"({len(self.state.flight_lines or [])} lines)"
        )
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        fig.tight_layout()
        self.plot_panel.set_figure(fig)

    def _render_flight_plan_plot(self):
        if self.state.flight_plan is None or self.state.flight_plan.empty:
            return

        flight_sequence = (
            self.state.flight_sequence
            if getattr(self.state, "flight_sequence", None) is not None
            else (self.state.optimization_result or {}).get("flight_sequence", [])
        )

        sig = inspect.signature(plot_flight_plan)
        if "flight_sequence" in sig.parameters:
            fig, _ax = plot_flight_plan(
                self.state.flight_plan,
                flight_sequence=flight_sequence,
                takeoff_airport=self.state.departure_airport,
                return_airport=self.state.return_airport,
            )
        else:
            fig, _ax = plot_flight_plan(
                self.state.flight_plan,
                flight_sequence=flight_sequence,
                takeoff_airport=self.state.departure_airport,
                return_airport=self.state.return_airport,
            )

        fig.tight_layout()
        self.plot_panel.set_figure(fig)

    def _render_altitude_plot(self):
        if self.state.flight_plan is None or self.state.flight_plan.empty:
            return
        fig, _ax = plot_altitude_trajectory(self.state.flight_plan)
        fig.tight_layout()
        self.plot_panel.set_figure(fig)



    # -----------------------------------------------------------------------
    # Export
    # -----------------------------------------------------------------------
    def _export_flight_plan_csv(self):
        plan = self.state.flight_plan
        if plan is None or plan.empty:
            QMessageBox.information(self, "Nothing to Export", "No flight plan available to export.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Export Flight Plan CSV", "hyplan_flight_plan.csv", "CSV Files (*.csv)"
        )
        if not path:
            return

        try:
            cols = ["segment_type", "segment_name", "distance", "time_to_segment"]
            available = [c for c in cols if c in plan.columns]
            plan[available].to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
            self.statusBar().showMessage(f"Exported flight plan to {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))


def main():
    app = QApplication(sys.argv)
    win = HyPlanWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
