"""
Amorphous — Structural & Dynamical Analysis of Soft Matter and Amorphous Systems
v0.0.1  |  C++17 backend (stubs) · PyQt6 UI · pybind11 bridge (pending)

New in v0.0.1:
  • Real MSD kernel — sliding-window ensemble average ⟨Δr²(τ)⟩:
      – All lag times τ = 1…max_lag computed in one vectorised NumPy pass
      – Per-type partial MSD curves
      – Diffusion coefficient D extracted from Einstein regime slope (log-log)
      – Running α(τ) = d log⟨Δr²⟩/d log τ — detects ballistic/diffusive/subdiffusive
      – MSD plot window with log-log + linear tabs, data table, PNG/SVG/CSV export
      – QThread background worker — UI never freezes
  • Colormap selector in right panel — 20 curated cmaps across 5 categories,
    live preview swatches, applies to By-Atom-ID and By-Z-Depth viewport modes

Previous development (v0.0.1 initial release):
  • Multi-frame XYZ trajectory, OVITO scrubber, live g(r), 2D viewport
"""

import sys
import re
import numpy as np
from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QLabel, QTreeWidget, QTreeWidgetItem, QStatusBar,
    QMenuBar, QMenu, QToolBar, QFrame, QTextEdit, QProgressBar,
    QTableWidget, QTableWidgetItem, QHeaderView, QTabWidget,
    QMessageBox, QFileDialog, QDockWidget, QListWidget, QListWidgetItem,
    QGroupBox, QGridLayout, QPushButton, QLineEdit, QComboBox, QSpinBox,
    QDoubleSpinBox, QCheckBox, QScrollArea, QSizePolicy, QSlider,
    QDialog, QDialogButtonBox, QFormLayout, QRadioButton, QButtonGroup
)
from PyQt6.QtCore import Qt, QSize, QTimer, pyqtSignal, QThread, QObject
from PyQt6.QtGui import (
    QFont, QColor, QPalette, QIcon, QAction, QActionGroup,
    QPixmap, QPainter, QBrush, QPen, QLinearGradient, QFontDatabase
)

import matplotlib
matplotlib.use("QtAgg")
matplotlib.rcParams['savefig.bbox']        = 'tight'
matplotlib.rcParams['savefig.pad_inches']  = 0
matplotlib.rcParams['savefig.dpi']         = 200
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401


# ─────────────────────────────────────────────────────────────────────────────
#  PALETTE
# ─────────────────────────────────────────────────────────────────────────────
PALETTE = {
    "bg_deep":       "#0A0C0F",
    "bg_panel":      "#0F1217",
    "bg_widget":     "#151A22",
    "bg_hover":      "#1C2330",
    "bg_selected":   "#1E3A5F",
    "border":        "#1F2B3A",
    "border_bright": "#2A3F5A",
    "accent_blue":   "#2F7FD4",
    "accent_cyan":   "#00C8D4",
    "accent_amber":  "#F5A623",
    "accent_green":  "#3DD68C",
    "accent_red":    "#E05252",
    "text_primary":  "#E8EDF5",
    "text_secondary":"#7A8EA8",
    "text_dim":      "#3D5070",
}

TYPE_COLOURS = [
    "#00C8D4",  # 1 cyan
    "#F5A623",  # 2 amber
    "#3DD68C",  # 3 green
    "#E05252",  # 4 red
    "#A67CFF",  # 5 purple
    "#FF6EB4",  # 6 pink
    "#FFD166",  # 7 yellow
    "#06D6A0",  # 8 teal
    "#EF476F",  # 9 crimson
    "#118AB2",  # 10 steel
]

def hex_to_qcolor(h: str) -> QColor:
    return QColor(h)


# ─────────────────────────────────────────────────────────────────────────────
#  STYLESHEET
# ─────────────────────────────────────────────────────────────────────────────
STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {PALETTE['bg_deep']};
    color: {PALETTE['text_primary']};
    font-family: "Consolas", "DejaVu Sans Mono", "Liberation Mono", "Courier New", monospace;
    font-size: 12px;
}}
QMenuBar {{
    background-color: {PALETTE['bg_panel']};
    color: {PALETTE['text_primary']};
    border-bottom: 1px solid {PALETTE['border']};
    padding: 2px 4px;
    font-family: "Segoe UI", "SF Pro Display", sans-serif;
    font-size: 12px;
    letter-spacing: 0.3px;
}}
QMenuBar::item {{ padding: 5px 12px; border-radius: 3px; }}
QMenuBar::item:selected, QMenuBar::item:pressed {{
    background-color: {PALETTE['bg_hover']};
    color: {PALETTE['accent_cyan']};
}}
QMenu {{
    background-color: {PALETTE['bg_panel']};
    border: 1px solid {PALETTE['border_bright']};
    border-radius: 4px;
    padding: 4px;
    font-family: "Segoe UI", sans-serif;
    font-size: 12px;
}}
QMenu::item {{ padding: 6px 28px 6px 16px; border-radius: 3px; color: {PALETTE['text_primary']}; }}
QMenu::item:selected {{ background-color: {PALETTE['bg_selected']}; color: {PALETTE['accent_cyan']}; }}
QMenu::item:disabled {{ color: {PALETTE['text_dim']}; }}
QMenu::separator {{ height: 1px; background: {PALETTE['border']}; margin: 4px 8px; }}
QToolBar {{
    background-color: {PALETTE['bg_panel']};
    border-bottom: 1px solid {PALETTE['border']};
    spacing: 3px; padding: 3px 6px;
}}
QToolBar::separator {{ width:1px; background:{PALETTE['border_bright']}; margin:4px 6px; }}
QToolButton {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px; padding: 5px 10px;
    color: {PALETTE['text_secondary']};
    font-size: 11px;
    font-family: "Segoe UI", sans-serif;
}}
QToolButton:hover {{
    background-color: {PALETTE['bg_hover']};
    border-color: {PALETTE['border_bright']};
    color: {PALETTE['text_primary']};
}}
QToolButton:pressed {{ background-color: {PALETTE['bg_selected']}; color: {PALETTE['accent_cyan']}; }}
QTabWidget::pane {{ border: 1px solid {PALETTE['border']}; background: {PALETTE['bg_panel']}; }}
QTabBar::tab {{
    background: {PALETTE['bg_widget']}; color: {PALETTE['text_secondary']};
    border: 1px solid {PALETTE['border']}; border-bottom: none;
    padding: 6px 16px; margin-right: 2px;
    font-family: "Segoe UI", sans-serif; font-size: 11px; letter-spacing: 0.3px;
}}
QTabBar::tab:selected {{ background: {PALETTE['bg_panel']}; color: {PALETTE['accent_cyan']}; border-bottom: 2px solid {PALETTE['accent_cyan']}; }}
QTabBar::tab:hover:!selected {{ background: {PALETTE['bg_hover']}; color: {PALETTE['text_primary']}; }}
QTreeWidget {{
    background-color: {PALETTE['bg_panel']}; border: 1px solid {PALETTE['border']};
    border-radius: 4px; alternate-background-color: {PALETTE['bg_widget']}; outline: none;
}}
QTreeWidget::item {{ padding: 4px 6px; border: none; }}
QTreeWidget::item:selected {{ background: {PALETTE['bg_selected']}; color: {PALETTE['accent_cyan']}; }}
QTreeWidget::item:hover:!selected {{ background: {PALETTE['bg_hover']}; }}
QTableWidget {{
    background: {PALETTE['bg_panel']}; gridline-color: {PALETTE['border']};
    border: 1px solid {PALETTE['border']}; border-radius: 4px; outline: none;
}}
QTableWidget::item {{ padding: 4px 8px; }}
QTableWidget::item:selected {{ background: {PALETTE['bg_selected']}; color: {PALETTE['accent_cyan']}; }}
QHeaderView::section {{
    background: {PALETTE['bg_widget']}; color: {PALETTE['text_secondary']};
    border: none; border-right: 1px solid {PALETTE['border']};
    border-bottom: 1px solid {PALETTE['border_bright']};
    padding: 5px 8px; font-size: 11px; letter-spacing: 0.5px;
    font-family: "Segoe UI", sans-serif;
}}
QTextEdit {{
    background: {PALETTE['bg_deep']}; color: {PALETTE['accent_green']};
    border: 1px solid {PALETTE['border']}; border-radius: 4px;
    font-family: "Consolas", monospace; font-size: 11px; padding: 6px;
    selection-background-color: {PALETTE['bg_selected']};
}}
QPushButton {{
    background-color: {PALETTE['bg_widget']}; color: {PALETTE['text_primary']};
    border: 1px solid {PALETTE['border_bright']}; border-radius: 4px;
    padding: 6px 16px; font-family: "Segoe UI", sans-serif; font-size: 12px;
}}
QPushButton:hover {{ background-color: {PALETTE['bg_hover']}; border-color: {PALETTE['accent_blue']}; color: {PALETTE['accent_cyan']}; }}
QPushButton:pressed {{ background-color: {PALETTE['bg_selected']}; }}
QPushButton#accent_btn {{
    background-color: {PALETTE['accent_blue']}; color: white; border: none; font-weight: 600;
}}
QPushButton#accent_btn:hover {{ background-color: #3A8FE4; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {PALETTE['bg_widget']}; color: {PALETTE['text_primary']};
    border: 1px solid {PALETTE['border_bright']}; border-radius: 4px;
    padding: 5px 8px; font-family: "Consolas", monospace; font-size: 12px;
    selection-background-color: {PALETTE['bg_selected']};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {PALETTE['accent_blue']};
}}
QComboBox::drop-down {{ border: none; padding-right: 8px; }}
QComboBox QAbstractItemView {{
    background: {PALETTE['bg_panel']}; border: 1px solid {PALETTE['border_bright']};
    selection-background-color: {PALETTE['bg_selected']}; color: {PALETTE['text_primary']};
}}
QGroupBox {{
    border: 1px solid {PALETTE['border']}; border-radius: 6px;
    margin-top: 16px; padding: 12px 8px 8px 8px;
    font-family: "Segoe UI", sans-serif; font-size: 11px;
    color: {PALETTE['text_secondary']}; letter-spacing: 0.5px;
}}
QGroupBox::title {{
    subcontrol-origin: margin; subcontrol-position: top left;
    left: 10px; top: -1px; padding: 0 6px;
    background: {PALETTE['bg_deep']}; color: {PALETTE['accent_cyan']}; font-weight: 600;
}}
QProgressBar {{
    background: {PALETTE['bg_widget']}; border: 1px solid {PALETTE['border']};
    border-radius: 3px; height: 6px; color: transparent;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
        stop:0 {PALETTE['accent_blue']}, stop:1 {PALETTE['accent_cyan']});
    border-radius: 3px;
}}
QScrollBar:vertical {{ background: {PALETTE['bg_panel']}; width: 8px; border-radius: 4px; }}
QScrollBar::handle:vertical {{ background: {PALETTE['border_bright']}; border-radius: 4px; min-height: 20px; }}
QScrollBar::handle:vertical:hover {{ background: {PALETTE['accent_blue']}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
QScrollBar:horizontal {{ background: {PALETTE['bg_panel']}; height: 8px; border-radius: 4px; }}
QScrollBar::handle:horizontal {{ background: {PALETTE['border_bright']}; border-radius: 4px; min-width: 20px; }}
QScrollBar::handle:horizontal:hover {{ background: {PALETTE['accent_blue']}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; }}
QSplitter::handle {{ background: {PALETTE['border']}; }}
QSplitter::handle:hover {{ background: {PALETTE['accent_blue']}; }}
QStatusBar {{
    background: {PALETTE['bg_panel']}; color: {PALETTE['text_secondary']};
    border-top: 1px solid {PALETTE['border']}; font-size: 11px;
    font-family: "Consolas", monospace; padding: 2px 8px;
}}
QStatusBar::item {{ border: none; }}
QSlider::groove:horizontal {{
    height: 4px; background: {PALETTE['bg_widget']};
    border-radius: 2px; border: 1px solid {PALETTE['border']};
}}
QSlider::handle:horizontal {{
    background: {PALETTE['accent_blue']}; border: none;
    width: 14px; height: 14px; border-radius: 7px; margin: -5px 0;
}}
QSlider::handle:horizontal:hover {{ background: {PALETTE['accent_cyan']}; }}
QSlider::sub-page:horizontal {{ background: {PALETTE['accent_blue']}; border-radius: 2px; }}
QLabel#section_header {{
    color: {PALETTE['accent_cyan']}; font-family: "Segoe UI", sans-serif;
    font-size: 10px; font-weight: 700; letter-spacing: 1.5px;
    padding: 4px 0 2px 0; border-bottom: 1px solid {PALETTE['border']};
}}
QLabel#badge {{
    background: {PALETTE['bg_selected']}; color: {PALETTE['accent_cyan']};
    border-radius: 8px; padding: 1px 7px; font-size: 10px;
}}
QDockWidget::title {{
    background: {PALETTE['bg_panel']}; padding: 6px 10px;
    border-bottom: 1px solid {PALETTE['border']};
    font-family: "Segoe UI", sans-serif; font-size: 11px;
    font-weight: 600; color: {PALETTE['text_secondary']}; letter-spacing: 0.8px;
}}
"""


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL — SimulationState
# ─────────────────────────────────────────────────────────────────────────────
class SimulationState:
    """
    Pure-data model. Positions stored as contiguous C-order float64 so they
    can be zero-copy passed to the C++ kernel via pybind11 later.
    """
    def __init__(self):
        self.ids:       np.ndarray | None = None
        self.types:     np.ndarray | None = None
        self.positions: np.ndarray | None = None   # (N,3) float64 C-order
        self.box:       np.ndarray | None = None   # (3,2) [[xlo,xhi],...]
        self.filename:  str = ""
        self.n_atoms:   int = 0
        self.n_types:   int = 0

    @property
    def is_loaded(self) -> bool:
        return self.positions is not None

    @property
    def box_lengths(self):
        return (self.box[:, 1] - self.box[:, 0]) if self.box is not None else None

    @property
    def volume(self):
        L = self.box_lengths
        return float(np.prod(L)) if L is not None else None

    @property
    def number_density(self):
        V = self.volume
        return self.n_atoms / V if V else None


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL — Trajectory  (multi-frame container)
# ─────────────────────────────────────────────────────────────────────────────
class Trajectory:
    """
    Container for a parsed multi-frame trajectory.
    Frames are stored as a list of SimulationState objects.
    All indexing is 0-based; timesteps come from the file comment line.
    """
    def __init__(self):
        self.frames:     list[SimulationState] = []
        self.timesteps:  list[int]             = []
        self.filename:   str                   = ""
        self.is_multi:   bool                  = False
        self.global_lo:  np.ndarray | None     = None   # (3,) global min per axis
        self.global_hi:  np.ndarray | None     = None   # (3,) global max per axis

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    @property
    def current_frame(self) -> SimulationState:
        return self.frames[0] if self.frames else None

    def frame(self, idx: int) -> SimulationState:
        return self.frames[idx]

    def is_2d(self) -> bool:
        """Return True if all Z-coordinates are essentially zero across all frames."""
        if not self.frames:
            return False
        sample = self.frames[::max(1, self.n_frames // 20)]  # sample every ~5%
        for st in sample:
            if st.positions is not None:
                z_range = st.positions[:, 2].max() - st.positions[:, 2].min()
                if z_range > 0.01:
                    return False
        return True

    def compute_global_bounds(self):
        """
        Scan ALL frames and store the global (x_min, x_max, y_min, y_max, z_min, z_max)
        so the viewport can use fixed axes throughout the trajectory — no jumping borders.
        Call once after all frames are parsed.
        """
        if not self.frames:
            return
        all_pos = np.concatenate([st.positions for st in self.frames], axis=0)
        self.global_lo = all_pos.min(axis=0)   # (3,)
        self.global_hi = all_pos.max(axis=0)   # (3,)


# ─────────────────────────────────────────────────────────────────────────────
#  I/O — ConfigReader
# ─────────────────────────────────────────────────────────────────────────────
class ConfigReader:
    """
    Auto-detects format and returns a Trajectory object.
    Supports:
      Amorphous .dat  — # comment header, columns: ID Type X Y Z  (single frame)
      XYZ            — single-frame or multi-frame  (N / comment / Elem X Y Z)
      LAMMPS dump    — ITEM: ATOMS id type x y z    (single frame)
    """

    @staticmethod
    def read(filepath: str) -> "Trajectory":
        text  = Path(filepath).read_text()
        lines = [l.strip() for l in text.splitlines()]

        traj = Trajectory()
        traj.filename = filepath

        if any("ITEM: ATOMS" in l for l in lines):
            st = ConfigReader._lammps(lines)
            st.filename = filepath
            traj.frames.append(st); traj.timesteps.append(0)
            traj.is_multi = False
            return traj

        non_comment = [l for l in lines if l and not l.startswith("#")]
        if non_comment and re.fullmatch(r"\d+", non_comment[0]):
            # Could be single or multi-frame XYZ
            return ConfigReader._xyz_trajectory(lines, filepath)

        st = ConfigReader._amorphous_dat(lines)
        st.filename = filepath
        traj.frames.append(st); traj.timesteps.append(0)
        traj.is_multi = False
        return traj

    @staticmethod
    def _xyz_trajectory(lines: list, filepath: str) -> "Trajectory":
        """
        Parse single or multi-frame XYZ file.
        Format per frame:
            <N>
            <comment>   ← may contain 'Timestep: 1234'
            <elem>  <x>  <y>  <z>
            ...
        """
        traj = Trajectory()
        traj.filename = filepath
        n_lines = len(lines)
        idx = 0
        type_map: dict[str, int] = {}
        tc = 1

        while idx < n_lines:
            # Skip blank lines between frames
            while idx < n_lines and not lines[idx]:
                idx += 1
            if idx >= n_lines:
                break
            # Expect atom count
            if not re.fullmatch(r"\d+", lines[idx]):
                idx += 1
                continue
            n_atoms = int(lines[idx]); idx += 1

            # Comment line → extract timestep if present
            comment = lines[idx] if idx < n_lines else ""; idx += 1
            ts_match = re.search(r'[Tt]imestep[:\s]+(\d+)', comment)
            timestep = int(ts_match.group(1)) if ts_match else len(traj.frames) * 1

            # Atom lines
            rows = []
            for _ in range(n_atoms):
                if idx >= n_lines:
                    break
                p = lines[idx].split(); idx += 1
                if len(p) < 4:
                    continue
                elem = p[0]
                if elem not in type_map:
                    type_map[elem] = tc; tc += 1
                try:
                    rows.append([type_map[elem],
                                 float(p[1]), float(p[2]), float(p[3])])
                except ValueError:
                    continue

            if not rows:
                continue

            arr = np.array(rows, dtype=np.float64)
            st  = SimulationState()
            st.filename  = filepath
            st.ids       = np.arange(1, len(arr) + 1, dtype=np.int64)
            st.types     = arr[:, 0].astype(np.int64)
            st.positions = np.ascontiguousarray(arr[:, 1:4], dtype=np.float64)
            st.n_atoms   = len(st.ids)
            st.n_types   = int(st.types.max())

            # Infer box from coordinate extents (centered or origin-based)
            pos = st.positions
            lo  = pos.min(axis=0)
            hi  = pos.max(axis=0)
            # If system is centred around 0, use symmetric box
            if abs(lo[:2].mean()) < 2.0 and abs(hi[:2].mean()) < 2.0:
                extent = np.maximum(np.abs(lo), np.abs(hi))
                # round to next 0.5 Å
                extent_r = np.round(extent / 0.5 + 0.5) * 0.5
                # For 2D systems (Z ≈ 0), set Z box to a dummy 1.0 Å
                # so MIC doesn't divide by zero
                if np.allclose(pos[:, 2], 0):
                    extent_r[2] = 0.5
                st.box = np.column_stack([-extent_r, extent_r]).astype(np.float64)
            else:
                lo_snap = np.where(lo < 0.5, 0.0, lo)
                hi_snap = np.round(hi / 0.5 + 0.5) * 0.5
                hi_snap = np.maximum(hi_snap, hi + 0.01)
                # For 2D systems: ensure Z extent is never zero
                if np.allclose(pos[:, 2], 0):
                    hi_snap[2] = lo_snap[2] + 1.0
                st.box = np.column_stack([lo_snap, hi_snap]).astype(np.float64)

            traj.frames.append(st)
            traj.timesteps.append(timestep)

        traj.is_multi = (traj.n_frames > 1)
        traj.compute_global_bounds()
        return traj

    @staticmethod
    def _amorphous_dat(lines) -> SimulationState:
        rows = []
        box_override = None

        for l in lines:
            if not l or not l.startswith("#"):
                # data line
                p = l.split()
                if len(p) < 5:
                    continue
                try:
                    rows.append([float(x) for x in p[:5]])
                except ValueError:
                    continue
            else:
                # look for inline box hint, e.g.:  # Box: 10.0 10.0 10.0
                m = re.search(r'[Bb]ox\s*[:=]?\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)', l)
                if m:
                    box_override = np.array([float(m.group(i)) for i in (1,2,3)])

        if not rows:
            raise ValueError("No valid data rows found.")
        arr = np.array(rows, dtype=np.float64)
        s = SimulationState()
        s.ids       = arr[:, 0].astype(np.int64)
        s.types     = arr[:, 1].astype(np.int64)
        s.positions = np.ascontiguousarray(arr[:, 2:5], dtype=np.float64)
        s.n_atoms   = len(s.ids)
        s.n_types   = int(s.types.max())

        if box_override is not None:
            # Box explicitly stated in header
            s.box = np.column_stack([np.zeros(3), box_override]).astype(np.float64)
        else:
            # Infer from coordinate extents.
            # For typical MD data the box origin is at (0,0,0) and coordinates
            # fill [0, L].  We snap lo→0 if it is within 0.5 Å of zero, and
            # round hi UP to the nearest 0.5 Å to recover the true box size
            # (e.g. 9.893 → 10.0,  14.72 → 15.0).
            lo = s.positions.min(axis=0)
            hi = s.positions.max(axis=0)
            lo_snap = np.where(lo < 0.5, 0.0, lo)
            hi_snap = np.round(hi / 0.5 + 0.5) * 0.5   # round up to next 0.5 Å
            # Safety: ensure hi_snap > actual max coordinate
            hi_snap = np.maximum(hi_snap, hi + 0.01)
            s.box = np.column_stack([lo_snap, hi_snap]).astype(np.float64)
        return s

    @staticmethod
    def _lammps(lines) -> SimulationState:
        box = np.zeros((3, 2))
        for i, l in enumerate(lines):
            if "ITEM: BOX BOUNDS" in l:
                for d in range(3):
                    p = lines[i+1+d].split()
                    box[d] = [float(p[0]), float(p[1])]
                break
        col_map = {}
        ai = None
        for i, l in enumerate(lines):
            if "ITEM: ATOMS" in l:
                ai = i
                for j, c in enumerate(l.replace("ITEM: ATOMS","").split()):
                    col_map[c.lower()] = j
                break
        if ai is None:
            raise ValueError("No ITEM: ATOMS found.")
        rows = []
        for l in lines[ai+1:]:
            if l.startswith("ITEM:") or not l:
                break
            p = l.split()
            try:
                rows.append([int(p[col_map.get("id",0)]),
                              int(p[col_map.get("type",1)]),
                              float(p[col_map.get("x",2)]),
                              float(p[col_map.get("y",3)]),
                              float(p[col_map.get("z",4)])])
            except (ValueError, IndexError):
                continue
        arr = np.array(rows, dtype=np.float64)
        s = SimulationState()
        s.ids       = arr[:, 0].astype(np.int64)
        s.types     = arr[:, 1].astype(np.int64)
        s.positions = np.ascontiguousarray(arr[:, 2:5], dtype=np.float64)
        s.n_atoms   = len(s.ids)
        s.n_types   = int(s.types.max())
        s.box       = box
        return s


# ─────────────────────────────────────────────────────────────────────────────
#  RDF ENGINE  — pure NumPy, O(N²), Minimum Image Convention
# ─────────────────────────────────────────────────────────────────────────────
class RDFKernel:
    """
    Computes the total and all partial radial distribution functions.

    Physics
    -------
    For a pair (i,j) with i < j the displacement vector under PBC is:

        d_α = x_α^i − x_α^j
        d_α -= L_α * round(d_α / L_α)     ← Minimum Image Convention

    The histogram is then normalised per shell:

        g(r) = n(r) / (N_pairs · 4π r² Δr · ρ)

    where ρ = N / V  is the number density and N_pairs = N(N-1)/2 for
    the total (or N_α * N_β  /  N_α*(N_α-1)/2 for cross / self partials).

    Running coordination number:
        n(r) = 4π ρ ∫₀ʳ r'² g(r') dr'   (cumulative trapezoidal rule)

    Parameters
    ----------
    positions : (N, 3) float64, C-contiguous   ← validated before call
    types     : (N,)   int64
    box_lengths: (3,)  float64  [Lx, Ly, Lz]
    r_max     : float — maximum r to compute
    dr        : float — bin width
    use_pbc   : bool  — apply Minimum Image Convention (default True)
    """

    @staticmethod
    def compute(
        positions:   np.ndarray,
        types:       np.ndarray,
        box_lengths: np.ndarray,
        r_max:       float,
        dr:          float,
        use_pbc:     bool = True,
        progress_cb  = None,          # callable(int 0-100) — optional
    ) -> dict:
        """
        Returns
        -------
        dict with keys:
          'r'          : (M,) bin centres
          'g_total'    : (M,) total g(r)
          'n_total'    : (M,) running coordination number
          'partials'   : dict  (t1, t2) → (M,) g_αβ(r)
          'n_partials' : dict  (t1, t2) → (M,) n_αβ(r)
          'rho'        : float  number density
          'n_atoms'    : int
          'r_max'      : float
          'dr'         : float
          'box'        : (3,) box lengths
        """
        # ── validation ──────────────────────────────────────────────────────
        if not positions.flags['C_CONTIGUOUS']:
            raise ValueError("positions array must be C-contiguous (row-major).")
        if positions.dtype != np.float64:
            raise TypeError(f"positions must be float64, got {positions.dtype}.")
        # For 2D systems (Z=0), ignore Z when checking MIC limit
        is_2d = np.allclose(positions[:, 2], 0)
        L_check = box_lengths[:2] if is_2d else box_lengths
        if r_max > 0.5 * L_check.min() and use_pbc:
            raise ValueError(
                f"r_max ({r_max:.3f} Å) exceeds half the shortest box length "
                f"({0.5*L_check.min():.3f} Å). "
                "Reduce r_max to satisfy the minimum image convention."
            )

        N   = len(positions)
        V   = float(np.prod(box_lengths))
        rho = N / V
        L   = box_lengths.astype(np.float64)

        # ── bin setup ────────────────────────────────────────────────────────
        n_bins = int(np.floor(r_max / dr))
        r_max  = n_bins * dr                      # snap to exact multiple
        bins   = np.arange(n_bins + 1) * dr       # bin edges
        r_mid  = bins[:-1] + 0.5 * dr             # bin centres

        shell_vol = (4.0 / 3.0) * np.pi * (bins[1:] ** 3 - bins[:-1] ** 3)

        # ── build type index ─────────────────────────────────────────────────
        unique_types = np.unique(types)
        type_indices = {t: np.where(types == t)[0] for t in unique_types}

        # pair list: (ta, tb) with ta <= tb
        pairs = [(ta, tb)
                 for i, ta in enumerate(unique_types)
                 for tb in unique_types[i:]]

        # histograms: total + per-pair
        hist_total = np.zeros(n_bins, dtype=np.float64)
        hist_part  = {p: np.zeros(n_bins, dtype=np.float64) for p in pairs}

        # ── O(N²) loop, vectorised over j for each i ─────────────────────────
        total_pairs_done = 0
        total_pairs      = N * (N - 1) // 2

        for i in range(N - 1):
            pos_i = positions[i]
            diff  = positions[i+1:] - pos_i         # (N-i-1, 3)

            if use_pbc:
                diff -= L * np.round(diff / L)       # MIC

            r2   = (diff ** 2).sum(axis=1)
            r_ij = np.sqrt(r2)

            mask = r_ij < r_max
            r_in = r_ij[mask]
            idx_j_in = np.arange(i + 1, N)[mask]

            # total histogram
            bin_idx = (r_in / dr).astype(np.int64)
            np.add.at(hist_total, bin_idx, 1)

            # partial histograms
            ti = int(types[i])
            for j_idx, r_val, b_idx in zip(idx_j_in, r_in, bin_idx):
                tj   = int(types[j_idx])
                key  = (min(ti, tj), max(ti, tj))
                hist_part[key][b_idx] += 1

            total_pairs_done += (N - 1 - i)
            if progress_cb and i % max(1, N // 50) == 0:
                pct = int(100 * total_pairs_done / total_pairs)
                progress_cb(min(pct, 99))

        # ── normalise total g(r) ─────────────────────────────────────────────
        N_pairs_total = N * (N - 1) / 2.0
        norm_total    = N_pairs_total * (shell_vol / V)   # = N_pairs * shell_vol * rho / N ... simplifies
        # Rigorous:  ideal gas expected count per shell = N_pairs * 4πr²Δr * ρ_pair
        # where ρ_pair = 2/(N·V) * N_pairs   →   norm = N_pairs * shell_vol * ρ
        # Both routes give the same result; we use the explicit shell-volume form:
        norm_total_correct = (N * (N - 1) / 2.0) * shell_vol * rho / (N / 2.0)
        # Simplest correct form:
        # g(r) = V * hist / (N * (N-1)/2 * 2 * shell_vol)  ... no
        # Standard: g(r) = (2V / N²) * (hist / shell_vol) for i≠j, i<j counted once
        g_total = (2.0 * V) / (N ** 2) * hist_total / shell_vol

        # ── normalise partials g_αβ(r) ──────────────────────────────────────
        g_part = {}
        for (ta, tb), hist in hist_part.items():
            Na = len(type_indices[ta])
            Nb = len(type_indices[tb])
            if ta == tb:
                # self-partial: i<j pairs → factor 2
                N_ab = Na * (Na - 1) / 2.0
                # g_aa(r) = V/(Na²) * 2*hist / shell_vol
                g_part[(ta, tb)] = (V / (Na ** 2)) * (2.0 * hist / shell_vol)
            else:
                # cross-partial: all Na*Nb pairs (each counted once since ta<tb)
                g_part[(ta, tb)] = (V / (Na * Nb)) * (hist / shell_vol)

        # ── running coordination number n(r) ─────────────────────────────────
        integrand_total = 4.0 * np.pi * rho * r_mid ** 2 * g_total * dr
        n_total = np.cumsum(integrand_total)

        n_part = {}
        for key, g_ab in g_part.items():
            ta, tb = key
            Nb = len(type_indices[tb])
            rho_b = Nb / V
            intg  = 4.0 * np.pi * rho_b * r_mid ** 2 * g_ab * dr
            n_part[key] = np.cumsum(intg)

        if progress_cb:
            progress_cb(100)

        return {
            'r':           r_mid,
            'g_total':     g_total,
            'n_total':     n_total,
            'partials':    g_part,
            'n_partials':  n_part,
            'rho':         rho,
            'n_atoms':     N,
            'r_max':       r_max,
            'dr':          dr,
            'box':         L,
            'unique_types':unique_types.tolist(),
        }


# ─────────────────────────────────────────────────────────────────────────────
#  RDF WORKER THREAD — keeps the UI responsive
# ─────────────────────────────────────────────────────────────────────────────
class RDFWorker(QObject):
    progress  = pyqtSignal(int)          # 0-100
    finished  = pyqtSignal(dict)         # result dict
    error     = pyqtSignal(str)          # error message

    def __init__(self, state: "SimulationState", params: dict):
        super().__init__()
        self._state  = state
        self._params = params

    def run(self):
        try:
            result = RDFKernel.compute(
                positions   = self._state.positions,
                types       = self._state.types,
                box_lengths = self._state.box_lengths,
                r_max       = self._params['r_max'],
                dr          = self._params['dr'],
                use_pbc     = self._params['use_pbc'],
                progress_cb = self.progress.emit,
            )
            self.finished.emit(result)
        except Exception as exc:
            self.error.emit(str(exc))



# ─────────────────────────────────────────────────────────────────────────────
#  MSD ENGINE  — sliding-window ensemble average, pure NumPy
# ─────────────────────────────────────────────────────────────────────────────
class MSDKernel:
    """
    Computes the mean-squared displacement via the sliding-window (Green-Kubo)
    estimator:

        ⟨Δr²(τ)⟩ = (1/N_atoms) · (1/N_origins(τ)) ·
                    Σ_{i} Σ_{t₀} |r_i(t₀+τ) − r_i(t₀)|²

    where N_origins(τ) = N_frames − τ  (all valid time origins for lag τ).

    This is O(N_atoms · N_frames · max_lag), but the inner loop over τ is a
    vectorised NumPy broadcast so it is fast for typical soft-matter systems.

    Parameters
    ----------
    positions_all : (N_frames, N_atoms, 3) float64  — unwrapped or MIC-wrapped
    types         : (N_atoms,) int64
    timesteps     : (N_frames,) int  — actual MD timestep numbers
    max_lag       : int  — maximum lag to compute (frames, not time units)
    use_pbc       : bool — apply MIC displacement unwrapping
    box_lengths   : (3,) float64 — needed when use_pbc=True
    progress_cb   : callable(int 0-100) — optional

    Returns
    -------
    dict with keys:
      'tau'         : (max_lag,) lag times in timestep units
      'msd_total'   : (max_lag,) ensemble-averaged total MSD  [Å²]
      'msd_types'   : {type_id: (max_lag,) partial MSD}
      'alpha'       : (max_lag,) local exponent d log⟨Δr²⟩/d log τ
      'D'           : float  diffusion coefficient from linear regime [Å²/step]
      'n_atoms'     : int
      'n_frames'    : int
      'max_lag'     : int
      'dt'          : float  mean timestep spacing
    """

    @staticmethod
    def compute(
        positions_all: np.ndarray,
        types:         np.ndarray,
        timesteps:     list,
        max_lag:       int,
        use_pbc:       bool       = True,
        box_lengths:   np.ndarray = None,
        progress_cb                = None,
    ) -> dict:

        N_frames, N_atoms, _ = positions_all.shape
        max_lag = min(max_lag, N_frames - 1)
        if max_lag < 1:
            raise ValueError("Need at least 2 frames to compute MSD.")

        ts  = np.asarray(timesteps, dtype=np.float64)
        dt  = float(np.diff(ts).mean()) if len(ts) > 1 else 1.0
        tau = np.arange(1, max_lag + 1, dtype=np.float64) * dt

        msd_total  = np.zeros(max_lag)
        unique_t   = np.unique(types)
        msd_types  = {int(t): np.zeros(max_lag) for t in unique_t}
        counts     = np.zeros(max_lag, dtype=np.int64)

        pos = positions_all  # (F, N, 3)

        for lag in range(1, max_lag + 1):
            if progress_cb:
                progress_cb(int(lag / max_lag * 100))

            n_origins = N_frames - lag
            # displacement for all origins at once:  (n_origins, N, 3)
            dr = pos[lag:lag + n_origins] - pos[:n_origins]

            if use_pbc and box_lengths is not None:
                L = box_lengths
                dr -= L * np.round(dr / L)

            r2 = (dr ** 2).sum(axis=2)   # (n_origins, N)
            msd_total[lag - 1]  = r2.mean()
            counts[lag - 1]     = n_origins

            for t in unique_t:
                mask = (types == t)
                msd_types[int(t)][lag - 1] = r2[:, mask].mean()

        # ── local exponent α = d log MSD / d log τ ──────────────────────────
        log_tau = np.log(tau)
        log_msd = np.log(np.maximum(msd_total, 1e-30))
        alpha   = np.gradient(log_msd, log_tau)

        # ── diffusion coefficient from last 40% of range (Einstein regime) ──
        start = int(max_lag * 0.6)
        if start < max_lag - 1:
            slope, _ = np.polyfit(tau[start:], msd_total[start:], 1)
            D = slope / 6.0   # 3D: MSD = 6Dt; use 4 for confirmed 2D
        else:
            D = 0.0

        return {
            'tau':       tau,
            'msd_total': msd_total,
            'msd_types': msd_types,
            'alpha':     alpha,
            'D':         D,
            'n_atoms':   N_atoms,
            'n_frames':  N_frames,
            'max_lag':   max_lag,
            'dt':        dt,
        }


class MSDWorker(QObject):
    """Runs MSDKernel in a background QThread."""
    progress = pyqtSignal(int)
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)

    def __init__(self, traj: "Trajectory", params: dict):
        super().__init__()
        self._traj   = traj
        self._params = params

    def run(self):
        try:
            p   = self._params
            all_pos = np.stack(
                [st.positions for st in self._traj.frames], axis=0
            ).astype(np.float64)          # (N_frames, N_atoms, 3)
            st0 = self._traj.frames[0]
            L   = st0.box_lengths if st0.box is not None else None
            result = MSDKernel.compute(
                positions_all = all_pos,
                types         = st0.types,
                timesteps     = self._traj.timesteps,
                max_lag       = p['max_lag'],
                use_pbc       = p['use_pbc'],
                box_lengths   = L,
                progress_cb   = self.progress.emit,
            )
            self.finished.emit(result)
        except Exception as exc:
            self.error.emit(str(exc))


# ─────────────────────────────────────────────────────────────────────────────
#  MSD PARAMETER DIALOG
# ─────────────────────────────────────────────────────────────────────────────
class MSDParamDialog(QDialog):
    def __init__(self, traj: "Trajectory", parent=None):
        super().__init__(parent)
        self._traj = traj
        self.setWindowTitle("Amorphous — MSD Parameters")
        self.setMinimumWidth(380)
        self.setStyleSheet(STYLESHEET + "QDialog{background:#0F1217;}")
        lay = QVBoxLayout(self); lay.setContentsMargins(16,16,16,16); lay.setSpacing(10)

        title = QLabel("Mean-Squared Displacement  ⟨Δr²(τ)⟩")
        title.setStyleSheet(f"color:{PALETTE['accent_cyan']};font-size:13px;font-weight:600;")
        lay.addWidget(title)

        form = QWidget(); fg = QFormLayout(form); fg.setSpacing(8)

        n_frames = traj.n_frames
        self.lag_spin = QSpinBox()
        self.lag_spin.setRange(1, max(1, n_frames - 1))
        self.lag_spin.setValue(min(n_frames - 1, max(1, n_frames // 2)))
        self.lag_spin.setSuffix("  frames")
        lag_note = QLabel(f"  max possible: {n_frames-1} frames")
        lag_note.setStyleSheet(f"color:{PALETTE['text_secondary']};font-size:10px;")
        lag_cont = QVBoxLayout(); lag_cont.setSpacing(2)
        lag_cont.addWidget(self.lag_spin); lag_cont.addWidget(lag_note)
        lag_w = QWidget(); lag_w.setLayout(lag_cont)
        fg.addRow("Max lag τ :", lag_w)
        lay.addWidget(form)

        opt_grp = QGroupBox("OPTIONS"); og = QVBoxLayout(opt_grp)
        self.pbc_chk = QCheckBox("Apply Minimum Image Convention (PBC)")
        self.pbc_chk.setChecked(True); og.addWidget(self.pbc_chk)
        self.per_type_chk = QCheckBox("Compute per-type partial MSD")
        self.per_type_chk.setChecked(True); og.addWidget(self.per_type_chk)
        lay.addWidget(opt_grp)

        # info label
        info = QLabel(
            f"  Trajectory: {n_frames} frames · "
            f"{traj.frames[0].n_atoms} atoms · "
            f"Δt = {np.diff(traj.timesteps[:2])[0] if len(traj.timesteps)>1 else 1} steps"
        )
        info.setStyleSheet(f"color:{PALETTE['text_secondary']};font-size:11px;")
        lay.addWidget(info)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.button(QDialogButtonBox.StandardButton.Ok).setText("  Compute MSD  ")
        btns.button(QDialogButtonBox.StandardButton.Ok).setObjectName("accent_btn")
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def get_params(self) -> dict:
        return {
            'max_lag':      self.lag_spin.value(),
            'use_pbc':      self.pbc_chk.isChecked(),
            'per_type':     self.per_type_chk.isChecked(),
        }


# ─────────────────────────────────────────────────────────────────────────────
#  MSD PLOT WINDOW
# ─────────────────────────────────────────────────────────────────────────────
class MSDPlotWindow(QDialog):
    """
    Rich pop-up for MSD results.
    Tab 1 — Log-log plot: ⟨Δr²(τ)⟩ + per-type partials + α(τ) on twin axis
    Tab 2 — Linear plot: same curves on linear axes + D annotation
    Tab 3 — Data table
    """
    def __init__(self, result: dict, params: dict,
                 filename: str = "", parent=None):
        super().__init__(parent)
        self._result   = result
        self._params   = params
        self._filename = filename

        self.setWindowTitle("Amorphous — MSD  ⟨Δr²(τ)⟩")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.Window)
        self.resize(1020, 700); self.setMinimumSize(760, 500)
        self.setStyleSheet(STYLESHEET + "QDialog{background:#0A0C0F;}")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8,8,8,8); lay.setSpacing(6)

        # title bar
        top = QHBoxLayout()
        title = QLabel("Mean-Squared Displacement  ⟨Δr²(τ)⟩")
        title.setStyleSheet(f"color:{PALETTE['accent_cyan']};font-size:14px;"
                            f"font-family:'Segoe UI';font-weight:600;")
        top.addWidget(title); top.addStretch()
        for lbl, tip, slot in [
            ("  Export PNG", "Save log-log plot as PNG", lambda: self._export("png")),
            ("  Export SVG", "Save log-log plot as SVG", lambda: self._export("svg")),
            ("  Export CSV", "Save MSD data",            self._export_csv),
        ]:
            b = QPushButton(lbl); b.setToolTip(tip); b.clicked.connect(slot)
            top.addWidget(b)
        close_btn = QPushButton("✕  Close"); close_btn.clicked.connect(self.close)
        top.addWidget(close_btn); lay.addLayout(top)

        self.tabs = QTabWidget()

        # ── Tab 1: log-log ─────────────────────────────────────────────────
        self.fig_log = Figure(figsize=(10, 5.5), facecolor="#0A0C0F")
        self.canvas_log = FigureCanvasQTAgg(self.fig_log)
        nav_log = NavigationToolbar2QT(self.canvas_log, self)
        nav_log.setStyleSheet(self._nav_style())
        log_tab = QWidget(); ll = QVBoxLayout(log_tab)
        ll.setContentsMargins(0,0,0,0)
        ll.addWidget(nav_log); ll.addWidget(self.canvas_log)
        self.tabs.addTab(log_tab, "  Log-Log  ")

        # ── Tab 2: linear ──────────────────────────────────────────────────
        self.fig_lin = Figure(figsize=(10, 5.5), facecolor="#0A0C0F")
        self.canvas_lin = FigureCanvasQTAgg(self.fig_lin)
        nav_lin = NavigationToolbar2QT(self.canvas_lin, self)
        nav_lin.setStyleSheet(self._nav_style())
        lin_tab = QWidget(); linl = QVBoxLayout(lin_tab)
        linl.setContentsMargins(0,0,0,0)
        linl.addWidget(nav_lin); linl.addWidget(self.canvas_lin)
        self.tabs.addTab(lin_tab, "  Linear  ")

        # ── Tab 3: data table ──────────────────────────────────────────────
        data_tab = QWidget(); dl = QVBoxLayout(data_tab)
        dl.setContentsMargins(6,6,6,6)
        tau      = result['tau']
        msd_tot  = result['msd_total']
        alpha    = result['alpha']
        msd_t    = result['msd_types']
        type_keys = sorted(msd_t.keys())
        col_hdrs  = ["τ (steps)", "⟨Δr²⟩ (Å²)", "α(τ)"] + \
                    [f"⟨Δr²⟩ type {t}" for t in type_keys]
        tbl = QTableWidget(len(tau), len(col_hdrs))
        tbl.setHorizontalHeaderLabels(col_hdrs)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        tbl.setAlternatingRowColors(True)
        for i in range(len(tau)):
            vals = [f"{tau[i]:.1f}", f"{msd_tot[i]:.6f}", f"{alpha[i]:.4f}"] + \
                   [f"{msd_t[t][i]:.6f}" for t in type_keys]
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                tbl.setItem(i, j, item)
        dl.addWidget(tbl)
        self.tabs.addTab(data_tab, "  Data Table  ")

        lay.addWidget(self.tabs, stretch=1)

        # stats bar
        D   = result['D']
        dt  = result['dt']
        stats = QLabel(
            f"  N = {result['n_atoms']}   ·   "
            f"N_frames = {result['n_frames']}   ·   "
            f"max τ = {result['max_lag']} frames ({result['max_lag']*dt:.0f} steps)   ·   "
            f"D ≈ {D:.4e} Å²/step  (Einstein regime, last 40%)"
        )
        stats.setStyleSheet(
            f"color:{PALETTE['text_secondary']};font-size:11px;"
            f"font-family:'DejaVu Sans Mono';background:{PALETTE['bg_panel']};"
            f"padding:4px 8px;border-top:1px solid {PALETTE['border']};"
        )
        lay.addWidget(stats)

        self._draw_loglog()
        self._draw_linear()

    @staticmethod
    def _nav_style():
        return (f"QToolBar{{background:{PALETTE['bg_panel']};border:none;spacing:2px;}}"
                f"QToolButton{{color:{PALETTE['text_secondary']};background:transparent;"
                f"border-radius:3px;padding:3px 6px;font-size:10px;}}"
                f"QToolButton:hover{{background:{PALETTE['bg_hover']};color:{PALETTE['text_primary']};}}")

    def _draw_loglog(self):
        self.fig_log.clear()
        result  = self._result
        tau     = result['tau']
        msd_tot = result['msd_total']
        msd_t   = result['msd_types']
        alpha   = result['alpha']

        ax  = self.fig_log.add_subplot(111)
        ax2 = ax.twinx()
        bg  = "#0A0C0F"
        ax.set_facecolor("#0D1118"); self.fig_log.patch.set_facecolor(bg)

        # ballistic (α=2) and diffusive (α=1) reference lines
        tau_ref = np.array([tau[0], tau[-1]])
        ax.plot(tau_ref, msd_tot[0] * (tau_ref / tau[0])**2,
                color=PALETTE['text_dim'], lw=0.8, ls=':', alpha=0.5,
                label='α=2 (ballistic)')
        ax.plot(tau_ref, msd_tot[0] * (tau_ref / tau[0])**1,
                color=PALETTE['text_dim'], lw=0.8, ls='--', alpha=0.5,
                label='α=1 (diffusive)')

        # total MSD
        ax.loglog(tau, msd_tot,
                  color=PALETTE['accent_cyan'], lw=2.2, zorder=4,
                  label='⟨Δr²(τ)⟩  total')

        # per-type partials
        for k, t in enumerate(sorted(msd_t.keys())):
            col = TYPE_COLOURS[k % len(TYPE_COLOURS)]
            ax.loglog(tau, msd_t[t],
                      color=col, lw=1.2, ls='--', alpha=0.75,
                      label=f'type {t}')

        # α(τ) on twin axis
        ax2.plot(tau, alpha,
                 color=PALETTE['accent_amber'], lw=1.4, ls='-.',
                 alpha=0.7, label='α(τ)')
        ax2.axhline(1.0, color=PALETTE['accent_amber'], lw=0.5,
                    ls=':', alpha=0.4)
        ax2.axhline(2.0, color=PALETTE['accent_amber'], lw=0.5,
                    ls=':', alpha=0.4)
        ax2.set_ylim(-0.1, 3.0)
        ax2.set_ylabel("α(τ)  =  d log⟨Δr²⟩ / d log τ",
                       color=PALETTE['accent_amber'], fontsize=9)
        ax2.tick_params(colors=PALETTE['accent_amber'], labelsize=8)
        ax2.spines['right'].set_edgecolor(PALETTE['accent_amber'])

        tc = PALETTE['text_secondary']
        ax.set_xlabel("τ  (MD steps)", color=tc, fontsize=11)
        ax.set_ylabel("⟨Δr²(τ)⟩  (Å²)", color=tc, fontsize=11)
        ax.tick_params(colors=PALETTE['text_dim'], labelsize=9)
        for sp in ax.spines.values(): sp.set_edgecolor(PALETTE['border'])
        ax.grid(color=PALETTE['border'], lw=0.4, alpha=0.6, which='both')

        # combined legend
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        leg = ax.legend(h1+h2, l1+l2, loc='upper left',
                        framealpha=0.0, fontsize=9)
        for txt in leg.get_texts():
            txt.set_color(PALETTE['text_secondary'])

        fname = Path(self._filename).name if self._filename else "traj"
        D = result['D']
        info = (f"file: {fname}\n"
                f"N = {result['n_atoms']}\n"
                f"frames = {result['n_frames']}\n"
                f"D ≈ {D:.3e} Å²/step")
        ax.text(0.98, 0.05, info,
                transform=ax.transAxes, va='bottom', ha='right',
                fontsize=8, color=PALETTE['text_secondary'],
                fontfamily='DejaVu Sans Mono',
                bbox=dict(boxstyle='round,pad=0.4',
                          facecolor=PALETTE['bg_panel'],
                          edgecolor=PALETTE['border'], alpha=0.85))

        ax.set_title("MSD  ⟨Δr²(τ)⟩  —  log-log",
                     color=tc, fontsize=12, pad=10)
        self.fig_log.tight_layout(pad=1.8)
        self.canvas_log.draw()

    def _draw_linear(self):
        self.fig_lin.clear()
        result  = self._result
        tau     = result['tau']
        msd_tot = result['msd_total']
        msd_t   = result['msd_types']
        D       = result['D']

        ax  = self.fig_lin.add_subplot(111)
        bg  = "#0A0C0F"
        ax.set_facecolor("#0D1118"); self.fig_lin.patch.set_facecolor(bg)

        # linear fit overlay (Einstein regime)
        start = int(result['max_lag'] * 0.6)
        if start < result['max_lag'] - 1:
            tau_fit = tau[start:]
            msd_fit = 6 * D * tau_fit   # 3D
            ax.plot(tau_fit, msd_fit,
                    color=PALETTE['text_dim'], lw=1.0, ls='--',
                    alpha=0.6, label=f'6Dt fit  D={D:.3e}')

        ax.plot(tau, msd_tot,
                color=PALETTE['accent_cyan'], lw=2.2, zorder=4,
                label='⟨Δr²(τ)⟩  total')

        for k, t in enumerate(sorted(msd_t.keys())):
            col = TYPE_COLOURS[k % len(TYPE_COLOURS)]
            ax.plot(tau, msd_t[t],
                    color=col, lw=1.2, ls='--', alpha=0.75,
                    label=f'type {t}')

        tc = PALETTE['text_secondary']
        ax.set_xlabel("τ  (MD steps)", color=tc, fontsize=11)
        ax.set_ylabel("⟨Δr²(τ)⟩  (Å²)", color=tc, fontsize=11)
        ax.tick_params(colors=PALETTE['text_dim'], labelsize=9)
        for sp in ax.spines.values(): sp.set_edgecolor(PALETTE['border'])
        ax.grid(color=PALETTE['border'], lw=0.4, alpha=0.6)
        ax.set_xlim(left=0); ax.set_ylim(bottom=0)

        leg = ax.legend(loc='upper left', framealpha=0.0, fontsize=9)
        for txt in leg.get_texts():
            txt.set_color(PALETTE['text_secondary'])

        ax.set_title("MSD  ⟨Δr²(τ)⟩  —  linear",
                     color=tc, fontsize=12, pad=10)
        self.fig_lin.tight_layout(pad=1.8)
        self.canvas_lin.draw()

    def _export(self, fmt: str):
        path, _ = QFileDialog.getSaveFileName(
            self, f"Save MSD as {fmt.upper()}", f"msd.{fmt}",
            f"{fmt.upper()} files (*.{fmt})"
        )
        if path:
            self.fig_log.savefig(path, dpi=200,
                                 facecolor=self.fig_log.get_facecolor(),
                                 bbox_inches='tight', pad_inches=0)

    def _export_csv(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export MSD data", "msd.csv", "CSV files (*.csv)"
        )
        if not path: return
        r   = self._result
        tau = r['tau']; msd = r['msd_total']; alpha = r['alpha']
        header = "tau_steps,msd_total_Ang2,alpha"
        cols   = [tau, msd, alpha]
        for t in sorted(r['msd_types'].keys()):
            header += f",msd_type{t}_Ang2"
            cols.append(r['msd_types'][t])
        np.savetxt(path, np.column_stack(cols),
                   delimiter=',', header=header, comments='', fmt='%.8f')


# ─────────────────────────────────────────────────────────────────────────────
#  RDF PARAMETER DIALOG
# ─────────────────────────────────────────────────────────────────────────────
class RDFParamDialog(QDialog):
    """
    Modal dialog to configure g(r) parameters before running.
    Validates r_max against the MIC constraint on accept.
    """
    def __init__(self, state: "SimulationState", parent=None):
        super().__init__(parent)
        self._state = state
        self.setWindowTitle("Compute g(r) — Parameters")
        self.setFixedWidth(420)
        self.setStyleSheet(STYLESHEET + "QDialog{background:#0F1217;}")

        lay = QVBoxLayout(self)
        lay.setSpacing(12)
        lay.setContentsMargins(16, 16, 16, 16)

        # ── header ───────────────────────────────────────────────────────────
        hdr = QLabel("Radial Distribution Function  g(r)")
        hdr.setStyleSheet(f"color:{PALETTE['accent_cyan']};font-size:14px;"
                          f"font-family:'Segoe UI';font-weight:600;letter-spacing:0.5px;")
        lay.addWidget(hdr)

        L     = state.box_lengths
        # For 2D systems Z-extent is a dummy 1 Å — use min of X,Y only
        is_2d = np.allclose(state.positions[:, 2], 0)
        L_eff = L[:2] if is_2d else L
        r_max_limit = float(0.5 * L_eff.min())
        r_max_default = round(min(r_max_limit * 0.95, 8.0), 2)

        # ── parameters form ───────────────────────────────────────────────────
        form = QGroupBox("PARAMETERS")
        fg   = QFormLayout(form)
        fg.setSpacing(10)

        self.r_max_spin = QDoubleSpinBox()
        self.r_max_spin.setRange(0.5, r_max_limit)
        self.r_max_spin.setValue(r_max_default)
        self.r_max_spin.setSingleStep(0.5)
        self.r_max_spin.setSuffix("  Å")
        self.r_max_spin.setDecimals(3)
        mic_note = QLabel(f"  MIC limit: {r_max_limit:.3f} Å  (½ · min box length)")
        mic_note.setStyleSheet(f"color:{PALETTE['text_secondary']};font-size:10px;")
        r_max_container = QVBoxLayout()
        r_max_container.setSpacing(2)
        r_max_container.addWidget(self.r_max_spin)
        r_max_container.addWidget(mic_note)
        r_max_w = QWidget(); r_max_w.setLayout(r_max_container)
        fg.addRow("r_max :", r_max_w)

        self.dr_spin = QDoubleSpinBox()
        self.dr_spin.setRange(0.005, 0.5)
        self.dr_spin.setValue(0.05)
        self.dr_spin.setSingleStep(0.005)
        self.dr_spin.setSuffix("  Å")
        self.dr_spin.setDecimals(3)
        fg.addRow("Δr :", self.dr_spin)

        lay.addWidget(form)

        # ── pair filter ───────────────────────────────────────────────────────
        pair_grp = QGroupBox("PAIR FILTER")
        pg = QVBoxLayout(pair_grp)
        self._pair_checks = {}
        unique = sorted(set(state.types.tolist()))
        pairs  = [(ta, tb) for i,ta in enumerate(unique) for tb in unique[i:]]
        row_w  = QWidget(); row_l = QHBoxLayout(row_w); row_l.setContentsMargins(0,0,0,0)
        for ta, tb in pairs:
            label = f"{ta}–{tb}"
            chk   = QCheckBox(label)
            chk.setChecked(True)
            col   = TYPE_COLOURS[(ta-1) % len(TYPE_COLOURS)]
            chk.setStyleSheet(f"color:{col};")
            self._pair_checks[(ta,tb)] = chk
            row_l.addWidget(chk)
        row_l.addStretch()
        pg.addWidget(row_w)
        lay.addWidget(pair_grp)

        # ── options ───────────────────────────────────────────────────────────
        opt_grp  = QGroupBox("OPTIONS")
        og = QVBoxLayout(opt_grp)
        self.pbc_chk = QCheckBox("Apply Minimum Image Convention (PBC)")
        self.pbc_chk.setChecked(True)
        og.addWidget(self.pbc_chk)
        self.peaks_chk = QCheckBox("Label first-peak positions on plot")
        self.peaks_chk.setChecked(True)
        og.addWidget(self.peaks_chk)
        self.coord_chk = QCheckBox("Show running coordination number n(r)")
        self.coord_chk.setChecked(True)
        og.addWidget(self.coord_chk)
        lay.addWidget(opt_grp)

        # ── n_bins preview ────────────────────────────────────────────────────
        self._bins_lbl = QLabel()
        self._bins_lbl.setStyleSheet(f"color:{PALETTE['text_secondary']};font-size:11px;")
        self._update_bins_label()
        self.r_max_spin.valueChanged.connect(self._update_bins_label)
        self.dr_spin.valueChanged.connect(self._update_bins_label)
        lay.addWidget(self._bins_lbl)

        # ── buttons ───────────────────────────────────────────────────────────
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.button(QDialogButtonBox.StandardButton.Ok).setText("  Compute g(r)  ")
        btns.button(QDialogButtonBox.StandardButton.Ok).setObjectName("accent_btn")
        btns.accepted.connect(self._on_accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def _update_bins_label(self):
        n = int(self.r_max_spin.value() / self.dr_spin.value())
        self._bins_lbl.setText(f"  → {n} bins   ({n} g(r) points)")

    def _on_accept(self):
        r_max = self.r_max_spin.value()
        L     = self._state.box_lengths
        is_2d = np.allclose(self._state.positions[:, 2], 0)
        L_eff = L[:2] if is_2d else L
        limit = 0.5 * L_eff.min()
        if r_max > limit and self.pbc_chk.isChecked():
            QMessageBox.warning(
                self, "MIC Violation",
                f"r_max ({r_max:.3f} Å) exceeds the MIC limit ({limit:.3f} Å).\n"
                "Please reduce r_max or disable PBC."
            )
            return
        self.accept()

    def get_params(self) -> dict:
        enabled_pairs = [k for k, chk in self._pair_checks.items() if chk.isChecked()]
        return {
            'r_max':         self.r_max_spin.value(),
            'dr':            self.dr_spin.value(),
            'use_pbc':       self.pbc_chk.isChecked(),
            'show_peaks':    self.peaks_chk.isChecked(),
            'show_coord':    self.coord_chk.isChecked(),
            'enabled_pairs': enabled_pairs,
        }


# ─────────────────────────────────────────────────────────────────────────────
#  RDF PLOT WINDOW — rich pop-up
# ─────────────────────────────────────────────────────────────────────────────
class RDFPlotWindow(QDialog):
    """
    Standalone pop-up window displaying the computed g(r).
    In trajectory mode supports three display modes:
      • Live     — recomputes g(r) each time the scrubber moves
      • Lock     — stays fixed at the frame it was first computed for
      • Average  — accumulates a running time-average over all visited frames
    """
    def __init__(self, result: dict, params: dict,
                 filename: str = "", frame_idx: int = 0, timestep: int = 0,
                 is_live: bool = False, parent=None):
        super().__init__(parent)
        self._result    = result
        self._params    = params
        self._filename  = filename
        self._frame_idx = frame_idx
        self._timestep  = timestep
        self._is_live   = is_live

        # Cumulative average state
        self._avg_count  = 1
        self._avg_g      = result['g_total'].copy()
        self._avg_n      = result['n_total'].copy()

        # Live computation worker/thread references
        self._live_thread   = None
        self._live_worker   = None
        self._live_running  = False   # True while a background RDF is in flight

        self.setWindowTitle("Amorphous — g(r)  Radial Distribution Function")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.Window)
        self.resize(1020, 680)
        self.setMinimumSize(760, 500)
        self.setStyleSheet(STYLESHEET + "QDialog{background:#0A0C0F;}")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        # ── title bar ──────────────────────────────────────────────────────
        top = QHBoxLayout()
        title = QLabel("Radial Distribution Function  g(r)")
        title.setStyleSheet(f"color:{PALETTE['accent_cyan']};font-size:14px;"
                            f"font-family:'Segoe UI';font-weight:600;letter-spacing:0.5px;")
        top.addWidget(title)
        top.addStretch()

        # Live-mode selector (only shown for trajectories)
        if is_live:
            self._mode_combo = QComboBox()
            self._mode_combo.addItems(["🔴  Live", "🔒  Lock", "⟨ ⟩  Average"])
            self._mode_combo.setFixedWidth(140)
            self._mode_combo.setToolTip(
                "Live: recompute g(r) at each frame\n"
                "Lock: keep g(r) fixed\n"
                "Average: time-average over all visited frames"
            )
            self._mode_combo.setCurrentIndex(0)
            top.addWidget(self._mode_combo)
            top.addSpacing(8)
        else:
            self._mode_combo = None

        for btn_label, btn_tip, btn_slot in [
            ("  Export PNG",  "Save as PNG",  lambda: self._export("png")),
            ("  Export SVG",  "Save as SVG",  lambda: self._export("svg")),
            ("  Export CSV",  "Save data",    self._export_csv),
        ]:
            b = QPushButton(btn_label); b.setToolTip(btn_tip)
            b.clicked.connect(btn_slot); top.addWidget(b)

        close_btn = QPushButton("✕  Close")
        close_btn.clicked.connect(self.close)
        top.addWidget(close_btn)
        lay.addLayout(top)

        # ── figure ─────────────────────────────────────────────────────────
        self.fig = Figure(figsize=(10, 5.5), facecolor="#0A0C0F",
                          tight_layout=False)
        self.canvas = FigureCanvasQTAgg(self.fig)
        nav = NavigationToolbar2QT(self.canvas, self)
        nav.setStyleSheet(f"""
            QToolBar{{background:{PALETTE['bg_panel']};border:none;spacing:2px;}}
            QToolButton{{color:{PALETTE['text_secondary']};background:transparent;
                         border-radius:3px;padding:3px 6px;font-size:10px;}}
            QToolButton:hover{{background:{PALETTE['bg_hover']};color:{PALETTE['text_primary']};}}
        """)

        # ── tabs: Plot | Data Table ─────────────────────────────────────────
        self.tabs = QTabWidget()
        plot_tab = QWidget()
        plot_lay = QVBoxLayout(plot_tab)
        plot_lay.setContentsMargins(0, 0, 0, 0)
        plot_lay.addWidget(nav)
        plot_lay.addWidget(self.canvas)
        self.tabs.addTab(plot_tab, "  g(r) Plot  ")

        data_tab   = QWidget()
        data_lay   = QVBoxLayout(data_tab)
        data_lay.setContentsMargins(6, 6, 6, 6)
        r_data     = result['r']
        g_data     = result['g_total']
        n_data     = result['n_total']
        partials   = result['partials']
        part_keys  = sorted(partials.keys())
        col_headers = ["r (Å)", "g_total(r)", "n_total(r)"] + \
                      [f"g_{ta}{tb}(r)" for ta, tb in part_keys] + \
                      [f"n_{ta}{tb}(r)" for ta, tb in part_keys]
        tbl = QTableWidget(len(r_data), len(col_headers))
        tbl.setHorizontalHeaderLabels(col_headers)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        tbl.setAlternatingRowColors(True)
        for row_i in range(len(r_data)):
            vals = [f"{r_data[row_i]:.4f}",
                    f"{g_data[row_i]:.6f}",
                    f"{n_data[row_i]:.6f}"]
            for k in part_keys:
                vals.append(f"{partials[k][row_i]:.6f}")
            for k in part_keys:
                vals.append(f"{result['n_partials'][k][row_i]:.6f}")
            for col_i, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                tbl.setItem(row_i, col_i, item)
        data_lay.addWidget(tbl)
        self.tabs.addTab(data_tab, "  Data Table  ")

        lay.addWidget(self.tabs, stretch=1)

        # ── stats bar ──────────────────────────────────────────────────────
        self._stats_bar = QLabel()
        self._stats_bar.setStyleSheet(
            f"color:{PALETTE['text_secondary']};font-size:11px;"
            f"font-family:Consolas;background:{PALETTE['bg_panel']};"
            f"padding:4px 8px;border-top:1px solid {PALETTE['border']};"
        )
        lay.addWidget(self._stats_bar)
        self._update_stats_bar(result)

        self._draw()

    def _update_stats_bar(self, result: dict):
        r_arr = result['r']
        g_arr = result['g_total']
        n_arr = result['n_total']
        rho   = result['rho']
        g_phys = g_arr.copy(); g_phys[r_arr < 1.0] = 0
        pk_idx = int(np.argmax(g_phys)) if g_phys.max() > 0 else int(np.argmax(g_arr))
        first_min_idx = pk_idx
        for fi in range(pk_idx + 1, len(g_arr) - 1):
            if g_arr[fi] < g_arr[fi-1] and g_arr[fi] < g_arr[fi+1]:
                first_min_idx = fi; break
        n_coord = n_arr[first_min_idx]
        mode_tag = ""
        if self._mode_combo is not None:
            mode_tag = f"  [{self._mode_combo.currentText().split()[1]}]  ·  "
        frame_tag = f"Frame {self._frame_idx}  ·  t = {self._timestep}  ·  " if self._is_live else ""
        self._stats_bar.setText(
            f"  {frame_tag}{mode_tag}"
            f"N = {result['n_atoms']}   ·   ρ = {rho:.5f} Å⁻³   ·   "
            f"Δr = {result['dr']:.3f} Å   ·   r_max = {result['r_max']:.3f} Å   ·   "
            f"1st peak: r = {r_arr[pk_idx]:.3f} Å,  g = {g_arr[pk_idx]:.3f}   ·   "
            f"Z₁ = {n_coord:.2f}"
        )

    # ── live update API (called by main window scrubber) ───────────────────
    def update_frame(self, state: "SimulationState", frame_idx: int,
                     timestep: int, params: dict):
        """
        Called by the main window whenever the scrubber moves.
        In Live mode: recomputes g(r) in a QThread and redraws.
        In Lock mode: does nothing.
        In Average mode: adds to the running sum and redraws.
        """
        if self._mode_combo is None:
            return
        mode = self._mode_combo.currentIndex()   # 0=Live, 1=Lock, 2=Average
        if mode == 1:   # Lock
            return

        self._frame_idx = frame_idx
        self._timestep  = timestep

        if mode == 0:   # Live — recompute in background
            self._live_compute(state, params)
        elif mode == 2: # Average
            self._live_compute(state, params, accumulate=True)

    def _live_compute(self, state, params, accumulate: bool = False):
        # Use a simple flag instead of isRunning() on a potentially-deleted C++ object
        if getattr(self, '_live_running', False):
            return
        self._live_running    = True
        self._live_accumulate = accumulate
        self._live_thread = QThread()
        self._live_worker = RDFWorker(state, params)
        self._live_worker.moveToThread(self._live_thread)
        self._live_thread.started.connect(self._live_worker.run)
        self._live_worker.finished.connect(self._on_live_done)
        self._live_worker.error.connect(self._on_live_error)
        # Clean up: quit thread, then schedule C++ deletion, then clear our flag
        self._live_worker.finished.connect(self._live_thread.quit)
        self._live_worker.error.connect(self._live_thread.quit)
        self._live_thread.finished.connect(self._live_thread.deleteLater)
        self._live_thread.finished.connect(self._clear_live_flag)
        self._live_thread.start()

    def _clear_live_flag(self):
        self._live_running = False
        self._live_thread  = None
        self._live_worker  = None

    def _on_live_error(self, msg: str):
        self._live_running = False
        self._live_thread  = None
        self._live_worker  = None

    def _on_live_done(self, result: dict):
        if self._live_accumulate:
            # Running average: accumulate g_total and n_total
            self._avg_count += 1
            w = 1.0 / self._avg_count
            self._avg_g = self._avg_g * (1 - w) + result['g_total'] * w
            self._avg_n = self._avg_n * (1 - w) + result['n_total'] * w
            # Build averaged result dict for drawing
            avg_result = dict(result)
            avg_result['g_total'] = self._avg_g
            avg_result['n_total'] = self._avg_n
            self._result = avg_result
        else:
            # Reset average when switching back to live
            self._avg_count = 1
            self._avg_g     = result['g_total'].copy()
            self._avg_n     = result['n_total'].copy()
            self._result    = result
        self._draw()
        self._update_stats_bar(self._result)

    def update_result(self, result: dict, params: dict,
                      frame_idx: int = 0, timestep: int = 0):
        """Replace current result and redraw (e.g. after explicit user Run g(r))."""
        self._result    = result
        self._params    = params
        self._frame_idx = frame_idx
        self._timestep  = timestep
        # Reset average
        self._avg_count = 1
        self._avg_g     = result['g_total'].copy()
        self._avg_n     = result['n_total'].copy()
        self._draw()
        self._update_stats_bar(result)

    # ── drawing ────────────────────────────────────────────────────────────
    def _draw(self):
        self.fig.clear()
        result  = self._result
        params  = self._params
        r       = result['r']
        g_tot   = result['g_total']
        n_tot   = result['n_total']
        rho     = result['rho']

        # Decide title suffix for live mode
        if self._is_live and self._mode_combo is not None:
            mode_idx = self._mode_combo.currentIndex()
            mode_str = ["Live", f"Lock (frame {self._frame_idx})",
                        f"Average (n={self._avg_count})"][mode_idx]
            title_suffix = f"  ·  Frame {self._frame_idx}  ·  t = {self._timestep}  ·  {mode_str}"
        else:
            title_suffix = ""

        show_coord = params.get('show_coord', True)

        if show_coord:
            ax  = self.fig.add_subplot(111)
            ax2 = ax.twinx()
        else:
            ax  = self.fig.add_subplot(111)
            ax2 = None

        bg = "#0A0C0F"
        ax.set_facecolor("#0D1118")
        self.fig.patch.set_facecolor(bg)

        # ── g(r) = 1 reference ────────────────────────────────────────────
        ax.axhline(1.0, color=PALETTE['text_dim'], linewidth=0.8,
                   linestyle='--', alpha=0.6, zorder=1, label='g(r) = 1  (ideal gas)')

        # ── total g(r) — filled area ──────────────────────────────────────
        ax.fill_between(r, g_tot, 1.0,
                        where=(g_tot >= 1.0),
                        color=PALETTE['accent_cyan'], alpha=0.12, zorder=2)
        ax.fill_between(r, g_tot, 1.0,
                        where=(g_tot < 1.0),
                        color=PALETTE['accent_red'], alpha=0.08, zorder=2)
        ax.plot(r, g_tot,
                color=PALETTE['accent_cyan'], linewidth=2.0,
                zorder=3, label='g(r)  total', solid_capstyle='round')

        # ── partials ─────────────────────────────────────────────────────
        enabled = params.get('enabled_pairs', list(result['partials'].keys()))
        partial_colours = [
            PALETTE['accent_amber'],
            PALETTE['accent_green'],
            "#A67CFF",
            "#FF6EB4",
            "#FFD166",
        ]
        for ci, key in enumerate(sorted(result['partials'].keys())):
            if key not in enabled:
                continue
            g_ab = result['partials'][key]
            col  = partial_colours[ci % len(partial_colours)]
            ta, tb = key
            ax.plot(r, g_ab, color=col, linewidth=1.3, alpha=0.85,
                    zorder=4, linestyle='--',
                    label=f'g$_{{{ta}{tb}}}$(r)', dashes=(5, 3))

        # ── coordination number (twin axis) ──────────────────────────────
        if ax2 is not None:
            ax2.plot(r, n_tot,
                     color=PALETTE['accent_amber'], linewidth=1.4,
                     linestyle=':', alpha=0.75, zorder=2, label='n(r)')
            ax2.set_ylabel("Running coordination number  n(r)",
                           color=PALETTE['accent_amber'], fontsize=10)
            ax2.tick_params(axis='y', colors=PALETTE['accent_amber'], labelsize=8)
            ax2.spines['right'].set_edgecolor(PALETTE['accent_amber'])
            ax2.set_ylim(bottom=0)
            for spine in ['top', 'left', 'bottom']:
                ax2.spines[spine].set_edgecolor(PALETTE['border'])

        # ── peak finder & annotations ─────────────────────────────────────
        if params.get('show_peaks', True):
            self._annotate_peaks(ax, r, g_tot)

        # ── axes styling ──────────────────────────────────────────────────
        tc = PALETTE['text_secondary']
        ax.set_xlabel("r  (Å)", color=tc, fontsize=11)
        ax.set_ylabel("g(r)", color=tc, fontsize=11)
        ax.tick_params(colors=tc, labelsize=9)
        ax.set_xlim(0, result['r_max'])
        ax.set_ylim(bottom=0)
        for spine in ax.spines.values():
            spine.set_edgecolor(PALETTE['border'])
        ax.grid(color=PALETTE['border'], linewidth=0.4, alpha=0.6)

        # ── legend ────────────────────────────────────────────────────────
        handles, labels = ax.get_legend_handles_labels()
        if ax2:
            h2, l2 = ax2.get_legend_handles_labels()
            handles += h2; labels += l2
        leg = ax.legend(handles, labels,
                        loc='upper right', framealpha=0.0,
                        fontsize=9)
        for txt in leg.get_texts():
            txt.set_color(PALETTE['text_secondary'])

        # ── info annotation box ───────────────────────────────────────────
        fname = Path(self._filename).name if self._filename else "config"
        info  = (f"file: {fname}\n"
                 f"N = {result['n_atoms']}\n"
                 f"ρ = {rho:.5f} Å⁻³\n"
                 f"Δr = {result['dr']:.3f} Å\n"
                 f"PBC: {'MIC' if self._params.get('use_pbc') else 'off'}")
        ax.text(0.02, 0.97, info,
                transform=ax.transAxes, va='top', ha='left',
                fontsize=8, color=PALETTE['text_secondary'],
                fontfamily='DejaVu Sans Mono',
                bbox=dict(boxstyle='round,pad=0.4',
                          facecolor=PALETTE['bg_panel'],
                          edgecolor=PALETTE['border'], alpha=0.85))

        ax.set_title("Radial Distribution Function  g(r)" + title_suffix,
                     color=tc, fontsize=11, pad=10,
                     fontfamily="DejaVu Sans")

        self.fig.tight_layout(pad=1.8)
        self.canvas.draw()

    @staticmethod
    def _annotate_peaks(ax, r, g, n_peaks: int = 4, min_height: float = 1.08,
                        min_r_physical: float = 1.0):
        """
        Label the n largest peaks above min_height, skipping r < min_r_physical
        to avoid annotating spurious sub-Angstrom contacts in un-equilibrated
        configurations.  Uses scipy.signal.find_peaks; falls back to a simple
        local-maxima scan if scipy is unavailable.
        """
        dr   = r[1] - r[0]
        # Only look at physically meaningful r range
        mask = r >= min_r_physical
        r_cut = r[mask]
        g_cut = g[mask]
        offset = np.sum(~mask)   # index offset back to original arrays

        if len(r_cut) < 3:
            return

        try:
            from scipy.signal import find_peaks as _find_peaks
            # min peak separation: 0.4 Å
            min_dist = max(1, int(0.4 / dr))
            peak_idx_local, _ = _find_peaks(g_cut, height=min_height,
                                             distance=min_dist, prominence=0.05)
        except Exception:
            # Fallback: simple local maxima
            peak_idx_local = np.array([
                i for i in range(1, len(g_cut) - 1)
                if g_cut[i] > g_cut[i-1] and g_cut[i] > g_cut[i+1]
                   and g_cut[i] >= min_height
            ])

        if len(peak_idx_local) == 0:
            return

        # Map back to full array indices
        peak_idx = peak_idx_local + offset

        # Keep top n_peaks by height
        if len(peak_idx) > n_peaks:
            heights = g[peak_idx]
            top     = np.argsort(heights)[::-1][:n_peaks]
            peak_idx = peak_idx[top]

        # Sort by r position for clean left-to-right annotation
        peak_idx = sorted(peak_idx)

        for rank, pk in enumerate(peak_idx):
            ax.axvline(r[pk], color=PALETTE['text_dim'],
                       linewidth=0.6, linestyle=':', alpha=0.45)
            # Stagger label heights to avoid overlap
            y_offset = g[pk] * (0.06 + 0.04 * (rank % 2))
            x_offset = max(0.12, r[pk] * 0.04)
            ax.annotate(
                f" {r[pk]:.2f} Å",
                xy=(r[pk], g[pk]),
                xytext=(r[pk] + x_offset, g[pk] + y_offset),
                fontsize=8,
                color=PALETTE['accent_green'],
                fontfamily='DejaVu Sans Mono',
                arrowprops=dict(arrowstyle='->', color=PALETTE['text_dim'],
                                lw=0.7, connectionstyle='arc3,rad=0.15'),
            )

    # ── export ─────────────────────────────────────────────────────────────
    def _export(self, fmt: str):
        path, _ = QFileDialog.getSaveFileName(
            self, f"Save g(r) as {fmt.upper()}", f"gofr.{fmt}",
            f"{fmt.upper()} files (*.{fmt})"
        )
        if path:
            self.fig.savefig(path, dpi=200,
                             facecolor=self.fig.get_facecolor(),
                             bbox_inches='tight', pad_inches=0)

    def _export_csv(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export g(r) data", "gofr.csv", "CSV files (*.csv)"
        )
        if not path:
            return
        r   = self._result['r']
        g   = self._result['g_total']
        n   = self._result['n_total']
        header = "r_Ang,g_total,n_total"
        cols   = [r, g, n]
        for key in sorted(self._result['partials'].keys()):
            ta, tb = key
            header += f",g_{ta}{tb}"
            cols.append(self._result['partials'][key])
        data = np.column_stack(cols)
        np.savetxt(path, data, delimiter=',',
                   header=header, comments='', fmt='%.8f')


# ─────────────────────────────────────────────────────────────────────────────
#  STUB DIALOG
# ─────────────────────────────────────────────────────────────────────────────
class StubDialog(QMessageBox):
    def __init__(self, title: str, description: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Amorphous — Feature Stub")
        self.setIcon(QMessageBox.Icon.Information)
        self.setText(f"<b style='color:#00C8D4;font-size:13px;'>{title}</b>")
        self.setInformativeText(
            f"{description}\n\n"
            "<i style='color:#7A8EA8;'>C++ kernel not yet implemented.</i>"
        )
        self.setStandardButtons(QMessageBox.StandardButton.Ok)
        self.setStyleSheet(STYLESHEET + "QMessageBox{background:#0F1217;min-width:420px;}")

def stub(title: str, description: str = ""):
    def _h(checked=False, _t=title, _d=description):
        StubDialog(_t, _d or f"Executes '{_t}'.").exec()
    return _h


# ─────────────────────────────────────────────────────────────────────────────
#  VIEW — 3D Viewport
# ─────────────────────────────────────────────────────────────────────────────
class Viewport3D(QWidget):
    """
    Smart viewport: automatically switches between 2D top-down scatter
    (for flat systems with Z ≈ 0) and full 3D scatter.
    Mode is set once when the trajectory is loaded via set_is_2d().
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self._state        = None
        self._colour_mode  = "type"
        self._atom_size    = 60
        self._show_box     = True
        self._show_axes    = True
        self._alpha        = 0.90
        self._is_2d        = False
        self._frame_idx    = 0
        self._timestep     = 0
        self._xlim         = None
        self._ylim         = None
        self._zlim         = None
        self._global_lo    = None
        self._global_hi    = None
        self._cmap         = "viridis"   # user-selectable colormap

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.fig    = Figure(figsize=(8, 6), facecolor="#0A0C0F")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.nav    = NavigationToolbar2QT(self.canvas, self)
        self.nav.setStyleSheet(f"""
            QToolBar {{ background:{PALETTE['bg_panel']}; border:none; spacing:2px; }}
            QToolButton {{ color:{PALETTE['text_secondary']}; background:transparent;
                           border-radius:3px; padding:3px 6px; font-size:10px; }}
            QToolButton:hover {{ background:{PALETTE['bg_hover']}; color:{PALETTE['text_primary']}; }}
        """)
        lay.addWidget(self.nav)
        lay.addWidget(self.canvas, stretch=1)
        self._draw_empty()

    def _draw_empty(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor("#0A0C0F")
        ax.text(0.5, 0.52, "⬡",  transform=ax.transAxes, ha="center", va="center",
                fontsize=80, color="#1F2B3A")
        ax.text(0.5, 0.34, "Viewport", transform=ax.transAxes, ha="center", va="center",
                fontsize=16, color="#3D5070")
        ax.text(0.5, 0.26, "Load a configuration file to visualise the system",
                transform=ax.transAxes, ha="center", va="center", fontsize=10, color="#2A3F5A")
        ax.set_axis_off()
        self.canvas.draw()

    def set_is_2d(self, v: bool):
        self._is_2d = v

    def set_global_bounds(self, lo: np.ndarray, hi: np.ndarray):
        """Store global coordinate bounds for fixed axes across all frames."""
        # Raw global extent — used for the simulation box outline
        self._global_lo = lo.copy()
        self._global_hi = hi.copy()
        # Padded limits — used for the axes (5% breathing room)
        pad = max((hi[0]-lo[0]), (hi[1]-lo[1])) * 0.05
        self._xlim = (lo[0] - pad, hi[0] + pad)
        self._ylim = (lo[1] - pad, hi[1] + pad)
        self._zlim = (lo[2] - pad, hi[2] + pad)

    def render(self, state: SimulationState, frame_idx: int = 0, timestep: int = 0):
        self._state     = state
        self._frame_idx = frame_idx
        self._timestep  = timestep
        self._redraw()

    def _redraw(self):
        if self._state is None or not self._state.is_loaded:
            self._draw_empty()
            return
        if self._is_2d:
            self._redraw_2d()
        else:
            self._redraw_3d()

    # ── 2D renderer ─────────────────────────────────────────────────────────
    def _redraw_2d(self):
        state = self._state
        pos   = state.positions
        types = state.types
        ids   = state.ids

        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor("#0D1118")
        self.fig.patch.set_facecolor("#0A0C0F")

        # ── Fixed global limits (set once at load, never per-frame) ─────────
        # This is the key fix: axes stay constant across all frames.
        if self._xlim is not None:
            ax.set_xlim(self._xlim)
            ax.set_ylim(self._ylim)
        else:
            # Fallback for single-frame files: use box with padding
            if state.box is not None:
                pad = max(state.box[0,1]-state.box[0,0],
                          state.box[1,1]-state.box[1,0]) * 0.05
                ax.set_xlim(state.box[0,0]-pad, state.box[0,1]+pad)
                ax.set_ylim(state.box[1,0]-pad, state.box[1,1]+pad)

        # set_aspect AFTER xlim/ylim so matplotlib honours them
        ax.set_aspect('equal', adjustable='box')

        # colour mapping
        norm, cmap = None, None
        if self._colour_mode == "type":
            colours = [TYPE_COLOURS[(int(t)-1) % len(TYPE_COLOURS)] for t in types]
        elif self._colour_mode == "id":
            norm    = mcolors.Normalize(vmin=ids.min(), vmax=ids.max())
            cmap    = matplotlib.colormaps[self._cmap]
            colours = cmap(norm(ids))
        else:
            z    = pos[:, 2]
            dz   = z.max() - z.min()
            if dz < 0.01:
                colours = [TYPE_COLOURS[0]] * len(types)
            else:
                norm    = mcolors.Normalize(vmin=z.min(), vmax=z.max())
                cmap    = matplotlib.colormaps[self._cmap]
                colours = cmap(norm(z))

        ax.scatter(pos[:,0], pos[:,1],
                   c=colours, s=self._atom_size * 2,
                   alpha=self._alpha, linewidths=0.5,
                   edgecolors=PALETTE['bg_deep'], zorder=3)

        # draw 2D simulation box — fixed global extent, never per-frame
        if self._show_box:
            if self._global_lo is not None:
                bx0, bx1 = self._global_lo[0], self._global_hi[0]
                by0, by1 = self._global_lo[1], self._global_hi[1]
            elif state.box is not None:
                bx0, bx1 = state.box[0, 0], state.box[0, 1]
                by0, by1 = state.box[1, 0], state.box[1, 1]
            else:
                bx0 = bx1 = by0 = by1 = None
            if bx0 is not None:
                ax.plot([bx0, bx1, bx1, bx0, bx0],
                        [by0, by0, by1, by1, by0],
                        color=PALETTE['border_bright'],
                        linewidth=1.2, alpha=0.8, zorder=2)

        # type legend
        if self._colour_mode == "type":
            unique_t = np.unique(types)
            handles  = [
                plt.Line2D([0],[0], marker="o", color="w", linewidth=0,
                           markerfacecolor=TYPE_COLOURS[(int(t)-1) % len(TYPE_COLOURS)],
                           markersize=8, label=f"Type {t}")
                for t in unique_t
            ]
            leg = ax.legend(handles=handles, loc="upper left",
                            framealpha=0.1, fontsize=9,
                            facecolor=PALETTE['bg_panel'])
            for txt in leg.get_texts():
                txt.set_color(PALETTE['text_secondary'])

        tc = PALETTE['text_secondary']
        ax.set_xlabel("X (Å)", color=tc, fontsize=10)
        ax.set_ylabel("Y (Å)", color=tc, fontsize=10)
        ax.tick_params(colors=PALETTE['text_dim'], labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(PALETTE['border'])
        ax.grid(color=PALETTE['border'], linewidth=0.3, alpha=0.5)
        if not self._show_axes:
            ax.set_axis_off()

        # colourbar
        if cmap is not None and norm is not None:
            lbl = "Atom ID" if self._colour_mode == "id" else "Z (Å)"
            sm  = cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
            cb  = self.fig.colorbar(sm, ax=ax, pad=0.02, shrink=0.7, aspect=25)
            cb.set_label(lbl, color=tc, fontsize=8)
            cb.ax.yaxis.set_tick_params(color=PALETTE['text_dim'], labelsize=7)
            plt.setp(cb.ax.yaxis.get_ticklabels(), color=tc)
            cb.outline.set_edgecolor(PALETTE['border'])

        fname = Path(state.filename).name if state.filename else "config"
        ax.set_title(
            f"{fname}  ·  N = {state.n_atoms}  ·  "
            f"Frame {self._frame_idx}  ·  t = {self._timestep}",
            color=PALETTE['text_secondary'], fontsize=10, pad=10
        )

        self.fig.tight_layout(pad=1.5)
        self.canvas.draw()

    # ── 3D renderer ─────────────────────────────────────────────────────────
    def _redraw_3d(self):
        state = self._state
        pos   = state.positions
        types = state.types
        ids   = state.ids

        self.fig.clear()
        ax = self.fig.add_subplot(111, projection="3d")
        ax.set_facecolor("#0A0C0F")
        self.fig.patch.set_facecolor("#0A0C0F")

        norm, cmap = None, None
        if self._colour_mode == "type":
            colours = [TYPE_COLOURS[(int(t)-1) % len(TYPE_COLOURS)] for t in types]
            unique_types = np.unique(types)
            handles = [
                plt.Line2D([0],[0], marker="o", color="w", linewidth=0,
                           markerfacecolor=TYPE_COLOURS[(int(t)-1) % len(TYPE_COLOURS)],
                           markersize=9, label=f"Type {t}")
                for t in unique_types
            ]
            leg = ax.legend(handles=handles, loc="upper left",
                            framealpha=0.0, fontsize=9)
            for txt in leg.get_texts():
                txt.set_color(PALETTE['text_secondary'])
        elif self._colour_mode == "id":
            norm    = mcolors.Normalize(vmin=ids.min(), vmax=ids.max())
            cmap    = matplotlib.colormaps[self._cmap]
            colours = cmap(norm(ids))
        else:
            z    = pos[:, 2]
            norm = mcolors.Normalize(vmin=z.min(), vmax=z.max())
            cmap = matplotlib.colormaps[self._cmap]
            colours = cmap(norm(z))

        ax.scatter(pos[:,0], pos[:,1], pos[:,2],
                   c=colours, s=self._atom_size, alpha=self._alpha,
                   depthshade=True, edgecolors="none", linewidths=0)

        if self._show_box and state.box is not None:
            self._draw_box_3d(ax, state.box)

        lo = state.box[:,0] if state.box is not None else pos.min(axis=0)
        hi = state.box[:,1] if state.box is not None else pos.max(axis=0)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])

        tc = PALETTE['text_dim']
        lc = PALETTE['text_secondary']
        for spine in [ax.xaxis, ax.yaxis, ax.zaxis]:
            spine.pane.fill = False
            spine.pane.set_edgecolor(PALETTE['border'])
            spine._axinfo["grid"]["color"]     = PALETTE['border']
            spine._axinfo["grid"]["linewidth"] = 0.4
        ax.tick_params(colors=tc, labelsize=8)
        ax.set_xlabel("X (Å)", color=lc, fontsize=9, labelpad=6)
        ax.set_ylabel("Y (Å)", color=lc, fontsize=9, labelpad=6)
        ax.set_zlabel("Z (Å)", color=lc, fontsize=9, labelpad=6)
        if not self._show_axes:
            ax.set_axis_off()

        fname = Path(state.filename).name if state.filename else "config"
        ax.set_title(
            f"{fname}  ·  N={state.n_atoms}  ·  "
            f"Frame {self._frame_idx}  ·  t={self._timestep}",
            color=PALETTE['text_secondary'], fontsize=10, pad=10
        )

        if cmap is not None and norm is not None:
            lbl = "Atom ID" if self._colour_mode == "id" else "Z (Å)"
            sm  = cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
            cb  = self.fig.colorbar(sm, ax=ax, pad=0.05, shrink=0.6, aspect=20)
            cb.set_label(lbl, color=lc, fontsize=8)
            cb.ax.yaxis.set_tick_params(color=tc, labelsize=7)
            plt.setp(cb.ax.yaxis.get_ticklabels(), color=tc)
            cb.outline.set_edgecolor(PALETTE['border'])

        self.fig.tight_layout(pad=1.5)
        self.canvas.draw()

    def _draw_box_3d(self, ax, box):
        lo, hi = box[:,0], box[:,1]
        corners = np.array([
            [lo[0],lo[1],lo[2]], [hi[0],lo[1],lo[2]],
            [hi[0],hi[1],lo[2]], [lo[0],hi[1],lo[2]],
            [lo[0],lo[1],hi[2]], [hi[0],lo[1],hi[2]],
            [hi[0],hi[1],hi[2]], [lo[0],hi[1],hi[2]],
        ])
        for a,b in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
                    (0,4),(1,5),(2,6),(3,7)]:
            ax.plot([corners[a,0],corners[b,0]],
                    [corners[a,1],corners[b,1]],
                    [corners[a,2],corners[b,2]],
                    color=PALETTE['border_bright'], linewidth=0.8, alpha=0.7)

    # ── public API ───────────────────────────────────────────────────────────
    def set_colour_mode(self, m): self._colour_mode = m; self._redraw()
    def set_cmap(self, name: str): self._cmap = name; self._redraw()
    def set_atom_size(self, v):   self._atom_size   = v; self._redraw()
    def set_show_box(self, v):    self._show_box    = v; self._redraw()
    def set_show_axes(self, v):   self._show_axes   = v; self._redraw()
    def set_alpha(self, v):       self._alpha       = v; self._redraw()




# ─────────────────────────────────────────────────────────────────────────────
#  VIEW — Plot placeholder
# ─────────────────────────────────────────────────────────────────────────────
class PlotPlaceholder(QWidget):
    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setContentsMargins(0,0,0,0)
        fig = Figure(figsize=(8,5), facecolor="#0A0C0F")
        cvs = FigureCanvasQTAgg(fig)
        ax  = fig.add_subplot(111); ax.set_facecolor("#0A0C0F")
        fig.patch.set_facecolor("#0A0C0F")
        ax.text(0.5,0.55,"⌇",transform=ax.transAxes,ha="center",va="center",fontsize=60,color="#1F2B3A")
        ax.text(0.5,0.38,name,transform=ax.transAxes,ha="center",va="center",fontsize=14,color="#3D5070")
        ax.text(0.5,0.28,"Run the analysis to populate this plot",
                transform=ax.transAxes,ha="center",va="center",fontsize=10,color="#2A3F5A")
        ax.set_axis_off(); cvs.draw(); lay.addWidget(cvs)


# ─────────────────────────────────────────────────────────────────────────────
#  VIEW — Data Table
# ─────────────────────────────────────────────────────────────────────────────
class DataTableTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setContentsMargins(6,6,6,6)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Atom ID","Type","X (Å)","Y (Å)","Z (Å)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setAlternatingRowColors(True)
        lay.addWidget(self.table)

    def populate(self, state: SimulationState):
        self.table.setRowCount(0)
        self.table.setRowCount(state.n_atoms)
        tc_map = {t: QColor(TYPE_COLOURS[(int(t)-1) % len(TYPE_COLOURS)])
                  for t in np.unique(state.types)}
        for i in range(state.n_atoms):
            typ_colour = tc_map[int(state.types[i])]
            for col, val in enumerate([
                str(int(state.ids[i])),
                str(int(state.types[i])),
                f"{state.positions[i,0]:.6f}",
                f"{state.positions[i,1]:.6f}",
                f"{state.positions[i,2]:.6f}",
            ]):
                item = QTableWidgetItem(val)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if col == 1:
                    item.setForeground(typ_colour)
                self.table.setItem(i, col, item)


# ─────────────────────────────────────────────────────────────────────────────
#  VIEW — Central tabs
# ─────────────────────────────────────────────────────────────────────────────
class ViewportPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setContentsMargins(0,0,0,0); lay.setSpacing(0)
        self.tabs = QTabWidget()
        self.tabs.setTabPosition(QTabWidget.TabPosition.North)
        lay.addWidget(self.tabs)

        self.viewport3d = Viewport3D()
        self.tabs.addTab(self.viewport3d,                          "  3D STRUCTURE  ")
        self.tabs.addTab(PlotPlaceholder("RDF — g(r)"),            "  g(r)  ")
        self.tabs.addTab(PlotPlaceholder("MSD — ⟨Δr²(t)⟩"),       "  MSD  ")
        self.tabs.addTab(PlotPlaceholder("Structure Factor S(q)"), "  S(q)  ")
        self.tabs.addTab(PlotPlaceholder("Van Hove G(r,t)"),       "  G(r,t) ")
        self.tabs.addTab(PlotPlaceholder("VACF(t)"),               "  VACF  ")
        self.data_table = DataTableTab()
        self.tabs.addTab(self.data_table,                          "  DATA TABLE  ")

    def load_state(self, state: SimulationState,
                   frame_idx: int = 0, timestep: int = 0):
        self.viewport3d.render(state, frame_idx=frame_idx, timestep=timestep)
        self.data_table.populate(state)
        self.tabs.setCurrentIndex(0)


# ─────────────────────────────────────────────────────────────────────────────
#  VIEW — Colour Legend
# ─────────────────────────────────────────────────────────────────────────────
class ColourLegend(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(4,4,4,4)
        self._lay.setSpacing(3)

    def update_legend(self, state: SimulationState):
        while self._lay.count():
            c = self._lay.takeAt(0)
            if c.widget(): c.widget().deleteLater()
        if not state.is_loaded: return
        for t in np.unique(state.types):
            cnt = int((state.types == t).sum())
            col = TYPE_COLOURS[(int(t)-1) % len(TYPE_COLOURS)]
            row = QWidget(); rl = QHBoxLayout(row)
            rl.setContentsMargins(0,0,0,0); rl.setSpacing(6)
            sw = QLabel("  "); sw.setFixedSize(16,16)
            sw.setStyleSheet(f"background:{col};border-radius:8px;border:1px solid rgba(255,255,255,0.15);")
            lb = QLabel(f"Type {t}"); lb.setStyleSheet(f"color:{col};font-size:11px;font-weight:600;")
            cn = QLabel(f"({cnt})"); cn.setStyleSheet(f"color:{PALETTE['text_secondary']};font-size:10px;")
            rl.addWidget(sw); rl.addWidget(lb); rl.addStretch(); rl.addWidget(cn)
            self._lay.addWidget(row)


# ─────────────────────────────────────────────────────────────────────────────
#  VIEW — Vis Controls (right panel)
# ─────────────────────────────────────────────────────────────────────────────
class VisualisationControls(QWidget):
    colour_mode_changed  = pyqtSignal(str)
    colormap_changed     = pyqtSignal(str)
    atom_size_changed    = pyqtSignal(int)
    box_toggled          = pyqtSignal(bool)
    axes_toggled         = pyqtSignal(bool)
    alpha_changed        = pyqtSignal(float)
    run_rdf_requested    = pyqtSignal()
    run_msd_requested    = pyqtSignal()

    # Curated colormaps grouped by perceptual category
    CMAPS = {
        "Perceptually Uniform": ["viridis", "plasma", "inferno", "magma", "cividis"],
        "Sequential":           ["Blues", "Greens", "Oranges", "Purples", "YlOrRd"],
        "Diverging":            ["coolwarm", "RdBu", "seismic", "bwr", "PiYG"],
        "Cyclic / Rainbow":     ["hsv", "twilight", "rainbow", "jet", "turbo"],
        "Qualitative":          ["tab10", "tab20", "Set1", "Set2", "Paired"],
    }
    # Flat ordered list for the combo box
    CMAP_LIST = [c for cats in CMAPS.values() for c in cats]

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setContentsMargins(6,6,6,6); lay.setSpacing(8)

        hdr = QLabel("VISUALISATION"); hdr.setObjectName("section_header"); lay.addWidget(hdr)

        # ── Colour mode ────────────────────────────────────────────────────
        cgrp = QGroupBox("COLOUR MAPPING"); cg = QVBoxLayout(cgrp)
        self.colour_combo = QComboBox()
        self.colour_combo.addItems(["By Type", "By Atom ID", "By Z Depth"])
        self.colour_combo.currentIndexChanged.connect(self._on_colour)
        cg.addWidget(self.colour_combo)

        # ── Colormap selector (shown when not "By Type") ───────────────────
        cmap_row = QHBoxLayout(); cmap_row.setSpacing(4)
        cmap_lbl = QLabel("Colormap:")
        cmap_lbl.setStyleSheet(f"color:{PALETTE['text_secondary']};font-size:11px;")
        cmap_row.addWidget(cmap_lbl)

        self.cmap_combo = QComboBox()
        self.cmap_combo.setFixedWidth(130)
        # Populate with group separators
        for group, names in self.CMAPS.items():
            self.cmap_combo.addItem(f"── {group} ──")
            idx = self.cmap_combo.count() - 1
            self.cmap_combo.model().item(idx).setEnabled(False)
            self.cmap_combo.model().item(idx).setForeground(
                QColor(PALETTE['text_dim']))
            for name in names:
                self.cmap_combo.addItem(name)
        # Default: viridis
        default_idx = self.CMAP_LIST.index("viridis")
        # offset for separators: 5 groups × 1 separator each
        self.cmap_combo.setCurrentIndex(default_idx + 5 + 1)
        self.cmap_combo.currentIndexChanged.connect(self._on_cmap)
        cmap_row.addWidget(self.cmap_combo)

        # Small swatch preview
        self.cmap_swatch = QLabel()
        self.cmap_swatch.setFixedSize(60, 16)
        self.cmap_swatch.setToolTip("Colormap preview")
        cmap_row.addWidget(self.cmap_swatch)
        cg.addLayout(cmap_row)
        self._update_swatch("viridis")

        self.legend = ColourLegend(); cg.addWidget(self.legend)
        lay.addWidget(cgrp)

        # Appearance
        agrp = QGroupBox("ATOM APPEARANCE"); ag = QGridLayout(agrp)
        ag.addWidget(QLabel("Size:"), 0, 0)
        self.size_sl = QSlider(Qt.Orientation.Horizontal)
        self.size_sl.setRange(5, 200); self.size_sl.setValue(40)
        self.size_lbl = QLabel("40"); self.size_lbl.setFixedWidth(30)
        self.size_sl.valueChanged.connect(self._on_size)
        ag.addWidget(self.size_sl, 0, 1); ag.addWidget(self.size_lbl, 0, 2)

        ag.addWidget(QLabel("Opacity:"), 1, 0)
        self.alpha_sl = QSlider(Qt.Orientation.Horizontal)
        self.alpha_sl.setRange(10, 100); self.alpha_sl.setValue(88)
        self.alpha_lbl = QLabel("88%"); self.alpha_lbl.setFixedWidth(36)
        self.alpha_sl.valueChanged.connect(self._on_alpha)
        ag.addWidget(self.alpha_sl, 1, 1); ag.addWidget(self.alpha_lbl, 1, 2)
        lay.addWidget(agrp)

        # Toggles
        tgrp = QGroupBox("DISPLAY"); tg = QVBoxLayout(tgrp)
        self.box_chk = QCheckBox("Show Simulation Box"); self.box_chk.setChecked(True)
        self.box_chk.toggled.connect(self.box_toggled.emit); tg.addWidget(self.box_chk)
        self.ax_chk  = QCheckBox("Show Axes");            self.ax_chk.setChecked(True)
        self.ax_chk.toggled.connect(self.axes_toggled.emit);  tg.addWidget(self.ax_chk)
        lay.addWidget(tgrp)

        # Analysis stubs
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setFrameShape(QFrame.Shape.NoFrame)
        cont = QWidget(); clay = QVBoxLayout(cont); clay.setSpacing(8); clay.setContentsMargins(0,0,0,0)
        ah = QLabel("ANALYSIS"); ah.setObjectName("section_header"); clay.addWidget(ah)

        rgrp = QGroupBox("RDF  g(r)"); rg = QGridLayout(rgrp)
        rg.addWidget(QLabel("r_max (Å):"), 0, 0)
        rm = QDoubleSpinBox(); rm.setRange(0.1,100); rm.setValue(15); rm.setSingleStep(0.5)
        rg.addWidget(rm, 0, 1)
        rg.addWidget(QLabel("Δr (Å):"), 1, 0)
        dr = QDoubleSpinBox(); dr.setRange(0.01,1); dr.setValue(0.05); dr.setSingleStep(0.01)
        rg.addWidget(dr, 1, 1)
        rg.addWidget(QLabel("Pair:"), 2, 0)
        pc = QComboBox(); pc.addItems(["All–All","1–1","1–2","2–2"]); rg.addWidget(pc, 2, 1)
        br = QPushButton("Run g(r)"); br.setObjectName("accent_btn")
        br.clicked.connect(self.run_rdf_requested.emit)
        rg.addWidget(br, 3, 0, 1, 2); clay.addWidget(rgrp)

        mgrp = QGroupBox("MSD  ⟨Δr²(τ)⟩"); mg = QGridLayout(mgrp)
        mg.addWidget(QLabel("Max lag:"), 0, 0)
        lg = QSpinBox(); lg.setRange(1,100000); lg.setValue(1000); mg.addWidget(lg, 0, 1)
        mg.addWidget(QCheckBox("Unwrap PBC"), 1, 0, 1, 2)
        bm = QPushButton("▶  Run MSD"); bm.setObjectName("accent_btn")
        bm.clicked.connect(self.run_msd_requested.emit)
        mg.addWidget(bm, 2, 0, 1, 2); clay.addWidget(mgrp)

        clay.addStretch(); scroll.setWidget(cont); lay.addWidget(scroll)

    def _on_colour(self, i):
        self.colour_mode_changed.emit(["type","id","z"][i])

    def _on_cmap(self, idx):
        txt = self.cmap_combo.itemText(idx)
        if txt.startswith("──"):
            return
        self._update_swatch(txt)
        self.colormap_changed.emit(txt)

    def _update_swatch(self, name: str):
        try:
            cmap = matplotlib.colormaps[name]
        except Exception:
            return
        W, H = 60, 16
        pix = QPixmap(W, H)
        pix.fill(QColor(PALETTE['bg_deep']))
        painter = QPainter(pix)
        for x in range(W):
            rgba = cmap(x / W)
            painter.setPen(QColor(
                int(rgba[0]*255), int(rgba[1]*255), int(rgba[2]*255), 255))
            painter.drawLine(x, 0, x, H)
        painter.end()
        self.cmap_swatch.setPixmap(pix)

    def get_current_cmap(self) -> str:
        txt = self.cmap_combo.currentText()
        return txt if not txt.startswith("──") else "viridis"

    def _on_size(self, v):   self.size_lbl.setText(str(v)); self.atom_size_changed.emit(v)
    def _on_alpha(self, v):  self.alpha_lbl.setText(f"{v}%"); self.alpha_changed.emit(v/100.0)
    def update_legend(self, state): self.legend.update_legend(state)


# ─────────────────────────────────────────────────────────────────────────────
#  VIEW — System Explorer (left panel)
# ─────────────────────────────────────────────────────────────────────────────
class SystemExplorer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setContentsMargins(6,6,6,6); lay.setSpacing(6)
        hdr = QLabel("SYSTEM EXPLORER"); hdr.setObjectName("section_header"); lay.addWidget(hdr)
        self.tree = QTreeWidget(); self.tree.setHeaderHidden(True)
        self.tree.setAlternatingRowColors(True); lay.addWidget(self.tree, stretch=1)

        igrp = QGroupBox("FRAME INFO"); ig = QGridLayout(igrp); ig.setSpacing(4)
        self._vals = {}
        for i, k in enumerate(["Atoms","N Types","Box X (Å)","Box Y (Å)","Box Z (Å)",
                                "Volume (Å³)","ρ (Å⁻³)"]):
            lbl = QLabel(k+":"); lbl.setStyleSheet(f"color:{PALETTE['text_secondary']};font-size:11px;")
            val = QLabel("—"); val.setStyleSheet(f"color:{PALETTE['accent_cyan']};font-family:Consolas;font-size:11px;")
            ig.addWidget(lbl,i,0); ig.addWidget(val,i,1); self._vals[k] = val
        lay.addWidget(igrp)
        self._empty()

    def _empty(self):
        self.tree.clear()
        r = QTreeWidgetItem(self.tree, ["📂  No files loaded"])
        r.setForeground(0, hex_to_qcolor(PALETTE['text_dim']))

    def update_state(self, state: SimulationState):
        self.tree.clear()
        fname = Path(state.filename).name if state.filename else "config"
        root = QTreeWidgetItem(self.tree, [f"📄  {fname}"])
        root.setForeground(0, hex_to_qcolor(PALETTE['accent_cyan'])); root.setExpanded(True)
        an = QTreeWidgetItem(root, [f"⚛  {state.n_atoms} atoms"])
        an.setForeground(0, hex_to_qcolor(PALETTE['text_primary']))
        tn = QTreeWidgetItem(root, [f"🎨  {state.n_types} types"])
        tn.setForeground(0, hex_to_qcolor(PALETTE['text_primary'])); tn.setExpanded(True)
        for t in np.unique(state.types):
            cnt = int((state.types==t).sum())
            col = TYPE_COLOURS[(int(t)-1)%len(TYPE_COLOURS)]
            ch  = QTreeWidgetItem(tn, [f"   ● Type {t}  ×{cnt}"])
            ch.setForeground(0, hex_to_qcolor(col))
        if state.box is not None:
            L   = state.box_lengths
            bn  = QTreeWidgetItem(root, [f"📦  {L[0]:.3f}×{L[1]:.3f}×{L[2]:.3f} Å"])
            bn.setForeground(0, hex_to_qcolor(PALETTE['text_secondary']))

        L = state.box_lengths; V = state.volume; rho = state.number_density
        for k, v in [("Atoms", str(state.n_atoms)),
                     ("N Types", str(state.n_types)),
                     ("Box X (Å)", f"{L[0]:.4f}" if L is not None else "—"),
                     ("Box Y (Å)", f"{L[1]:.4f}" if L is not None else "—"),
                     ("Box Z (Å)", f"{L[2]:.4f}" if L is not None else "—"),
                     ("Volume (Å³)", f"{V:.3f}" if V else "—"),
                     ("ρ (Å⁻³)", f"{rho:.5f}" if rho else "—")]:
            self._vals[k].setText(v)


# ─────────────────────────────────────────────────────────────────────────────
#  VIEW — Console
# ─────────────────────────────────────────────────────────────────────────────
class ConsolePanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setContentsMargins(6,4,6,4); lay.setSpacing(4)
        top = QHBoxLayout()
        hdr = QLabel("OUTPUT CONSOLE"); hdr.setObjectName("section_header"); top.addWidget(hdr)
        top.addStretch()
        clr = QPushButton("Clear"); clr.setFixedSize(54,22); top.addWidget(clr)
        lay.addLayout(top)
        self.log = QTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(130)
        clr.clicked.connect(self.log.clear); lay.addWidget(self.log)
        self._banner()

    def _banner(self):
        self.log.setHtml(f"""
        <span style='color:{PALETTE["accent_cyan"]};'>
        ╔══════════════════════════════════════════════════╗<br>
        ║  AMORPHOUS v0.0.1 — Soft Matter Analysis Suite   ║<br>
        ║  C++17 backend · PyQt6 · pybind11 bridge         ║<br>
        ╚══════════════════════════════════════════════════╝
        </span><br>
        <span style='color:{PALETTE["text_secondary"]};'>&nbsp;Ready.</span>
        """)

    def log_info(self, m): self._p(m, PALETTE['text_primary'])
    def log_ok(self,   m): self._p(m, PALETTE['accent_green'])
    def log_warn(self, m): self._p(m, PALETTE['accent_amber'])
    def log_err(self,  m): self._p(m, PALETTE['accent_red'])
    def _p(self, m, c): self.log.append(f"<span style='color:{c};'>&gt;&gt; {m}</span>")


# ─────────────────────────────────────────────────────────────────────────────
#  VIEW — Status Bar
# ─────────────────────────────────────────────────────────────────────────────
class AmorphousStatusBar(QStatusBar):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.st = QLabel("  Ready")
        self.st.setStyleSheet(f"color:{PALETTE['accent_green']};font-size:11px;")
        self.addWidget(self.st)
        self.addPermanentWidget(QLabel("  "))

        self.pb = QProgressBar(); self.pb.setFixedWidth(180)
        self.pb.setValue(0); self.pb.setVisible(False)
        self.addPermanentWidget(self.pb)
        self.addPermanentWidget(self._sep())

        self.al = QLabel("  Atoms: —")
        self.al.setStyleSheet(f"color:{PALETTE['text_secondary']};font-size:11px;")
        self.addPermanentWidget(self.al)
        self.addPermanentWidget(self._sep())

        self.bl = QLabel("  Box: —  ")
        self.bl.setStyleSheet(f"color:{PALETTE['text_secondary']};font-size:11px;")
        self.addPermanentWidget(self.bl)
        self.addPermanentWidget(self._sep())

        badge = QLabel("  BACKEND: C++17  "); badge.setObjectName("badge")
        self.addPermanentWidget(badge)

    def _sep(self):
        f = QFrame(); f.setFrameShape(QFrame.Shape.VLine)
        f.setStyleSheet(f"color:{PALETTE['border_bright']};"); return f

    def update_state(self, state: SimulationState):
        self.al.setText(f"  Atoms: {state.n_atoms}  ({state.n_types} types)")
        L = state.box_lengths
        if L is not None:
            self.bl.setText(f"  Box: {L[0]:.2f}×{L[1]:.2f}×{L[2]:.2f} Å  ")
        self.st.setText("  Loaded")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN WINDOW
# ─────────────────────────────────────────────────────────────────────────────
class AmorphousMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Amorphous  ·  Structural & Dynamical Analysis Suite  v0.0.1")
        self.setMinimumSize(1280, 800); self.resize(1600, 960)
        self._state  = None      # current SimulationState (active frame)
        self._traj   = None      # Trajectory object (may be multi-frame)
        self._rdf_window = None  # live RDF pop-up (kept alive)
        self._rdf_params = None  # last used RDF params (for live update)
        self._build_menubar()
        self._build_toolbar()
        self._build_central()
        self._build_docks()
        self._build_statusbar()
        self.console.log_warn("GUI v0.0.1 — Amorphous initial public release.")

    # ── Central ────────────────────────────────────────────────────────────
    def _build_central(self):
        c = QWidget(); self.setCentralWidget(c)
        ml = QVBoxLayout(c); ml.setContentsMargins(4,4,4,4); ml.setSpacing(4)

        hs = QSplitter(Qt.Orientation.Horizontal); hs.setHandleWidth(4)
        self.explorer = SystemExplorer()
        self.explorer.setMinimumWidth(200); self.explorer.setMaximumWidth(290)
        hs.addWidget(self.explorer)

        self.viewport = ViewportPanel(); hs.addWidget(self.viewport)

        self.vis_ctrl = VisualisationControls()
        self.vis_ctrl.setMinimumWidth(220); self.vis_ctrl.setMaximumWidth(310)
        hs.addWidget(self.vis_ctrl)
        hs.setStretchFactor(0,0); hs.setStretchFactor(1,1); hs.setStretchFactor(2,0)

        vp3 = self.viewport.viewport3d
        self.vis_ctrl.colour_mode_changed.connect(vp3.set_colour_mode)
        self.vis_ctrl.colormap_changed.connect(vp3.set_cmap)
        self.vis_ctrl.atom_size_changed.connect(vp3.set_atom_size)
        self.vis_ctrl.box_toggled.connect(vp3.set_show_box)
        self.vis_ctrl.axes_toggled.connect(vp3.set_show_axes)
        self.vis_ctrl.alpha_changed.connect(vp3.set_alpha)
        self.vis_ctrl.run_rdf_requested.connect(self._run_rdf)
        self.vis_ctrl.run_msd_requested.connect(self._run_msd)

        vs = QSplitter(Qt.Orientation.Vertical); vs.setHandleWidth(4)
        vs.addWidget(hs)
        self.console = ConsolePanel(); self.console.setMaximumHeight(170); vs.addWidget(self.console)
        vs.setStretchFactor(0,1); vs.setStretchFactor(1,0)
        ml.addWidget(vs)

    # ── Docks ──────────────────────────────────────────────────────────────
    def _build_docks(self):
        dk = QDockWidget("  TRAJECTORY SCRUBBER", self)
        dk.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        dk.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable |
                       QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        dk.setMinimumHeight(72)

        w   = QWidget()
        w.setStyleSheet(f"background:{PALETTE['bg_panel']};")
        vl  = QVBoxLayout(w)
        vl.setContentsMargins(8, 6, 8, 6)
        vl.setSpacing(4)

        # ── row 1: full-width slider ──────────────────────────────────────
        self.traj_slider = QSlider(Qt.Orientation.Horizontal)
        self.traj_slider.setRange(0, 0)
        self.traj_slider.setValue(0)
        self.traj_slider.setTickPosition(QSlider.TickPosition.NoTicks)
        self.traj_slider.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                height: 6px; background: {PALETTE['bg_widget']};
                border-radius: 3px; border: 1px solid {PALETTE['border']};
            }}
            QSlider::handle:horizontal {{
                background: {PALETTE['accent_cyan']}; border: none;
                width: 16px; height: 16px; border-radius: 8px; margin: -5px 0;
            }}
            QSlider::handle:horizontal:hover {{ background: #00E5F0; }}
            QSlider::sub-page:horizontal {{
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 {PALETTE['accent_blue']}, stop:1 {PALETTE['accent_cyan']});
                border-radius: 3px;
            }}
        """)
        self.traj_slider.valueChanged.connect(self._on_frame_changed)
        vl.addWidget(self.traj_slider)

        # ── row 2: controls ───────────────────────────────────────────────
        rl = QHBoxLayout(); rl.setSpacing(4)

        # Step buttons
        btn_style = (f"QPushButton {{ background:{PALETTE['bg_widget']}; "
                     f"color:{PALETTE['text_primary']}; "
                     f"border:1px solid {PALETTE['border_bright']}; "
                     f"border-radius:4px; padding:3px 8px; font-size:14px; }}"
                     f"QPushButton:hover {{ background:{PALETTE['bg_hover']}; "
                     f"color:{PALETTE['accent_cyan']}; }}"
                     f"QPushButton:pressed {{ background:{PALETTE['bg_selected']}; }}")

        self._btn_first = QPushButton("⏮"); self._btn_first.setFixedSize(32, 28)
        self._btn_first.setStyleSheet(btn_style)
        self._btn_first.setToolTip("First frame")
        self._btn_first.clicked.connect(lambda: self._jump_to(0))
        rl.addWidget(self._btn_first)

        self._btn_prev = QPushButton("◀"); self._btn_prev.setFixedSize(32, 28)
        self._btn_prev.setStyleSheet(btn_style)
        self._btn_prev.setToolTip("Previous frame")
        self._btn_prev.clicked.connect(lambda: self._step(-1))
        rl.addWidget(self._btn_prev)

        self._btn_play = QPushButton("▶  Play"); self._btn_play.setFixedWidth(80)
        self._btn_play.setStyleSheet(
            f"QPushButton {{ background:{PALETTE['accent_blue']}; color:white; "
            f"border:none; border-radius:4px; padding:3px 10px; font-size:11px; font-weight:600; }}"
            f"QPushButton:hover {{ background:#3A8FE4; }}"
            f"QPushButton:pressed {{ background:{PALETTE['bg_selected']}; }}"
        )
        self._btn_play.setToolTip("Play / Pause animation")
        self._btn_play.clicked.connect(self._toggle_play)
        rl.addWidget(self._btn_play)

        self._btn_next = QPushButton("▶"); self._btn_next.setFixedSize(32, 28)
        self._btn_next.setStyleSheet(btn_style)
        self._btn_next.setToolTip("Next frame")
        self._btn_next.clicked.connect(lambda: self._step(+1))
        rl.addWidget(self._btn_next)

        self._btn_last = QPushButton("⏭"); self._btn_last.setFixedSize(32, 28)
        self._btn_last.setStyleSheet(btn_style)
        self._btn_last.setToolTip("Last frame")
        self._btn_last.clicked.connect(lambda: self._jump_to(self._traj.n_frames - 1 if self._traj else 0))
        rl.addWidget(self._btn_last)

        rl.addSpacing(12)

        # Frame counter
        lbl_f = QLabel("Frame:")
        lbl_f.setStyleSheet(f"color:{PALETTE['text_secondary']};font-size:11px;")
        rl.addWidget(lbl_f)
        self._frame_spin = QSpinBox()
        self._frame_spin.setRange(0, 0)
        self._frame_spin.setValue(0)
        self._frame_spin.setFixedWidth(80)
        self._frame_spin.setStyleSheet(
            f"QSpinBox {{ background:{PALETTE['bg_widget']}; color:{PALETTE['accent_cyan']}; "
            f"border:1px solid {PALETTE['border_bright']}; border-radius:3px; "
            f"font-family:Consolas; font-size:12px; padding:2px 6px; }}"
        )
        self._frame_spin.valueChanged.connect(self._on_spin_changed)
        rl.addWidget(self._frame_spin)

        lbl_of = QLabel("/ 0")
        lbl_of.setStyleSheet(f"color:{PALETTE['text_secondary']};font-size:11px;")
        self._of_label = lbl_of
        rl.addWidget(lbl_of)

        rl.addSpacing(16)

        # Timestep display
        self._ts_label = QLabel("⏱  t = 0")
        self._ts_label.setStyleSheet(
            f"color:{PALETTE['accent_amber']};font-family:Consolas;font-size:12px;"
        )
        rl.addWidget(self._ts_label)

        rl.addStretch()

        # Speed selector
        lbl_sp = QLabel("Speed:")
        lbl_sp.setStyleSheet(f"color:{PALETTE['text_secondary']};font-size:11px;")
        rl.addWidget(lbl_sp)
        self._speed_combo = QComboBox()
        self._speed_combo.addItems(["× ½", "× 1", "× 2", "× 5", "× 10"])
        self._speed_combo.setCurrentIndex(1)
        self._speed_combo.setFixedWidth(72)
        self._speed_combo.setStyleSheet(
            f"QComboBox {{ background:{PALETTE['bg_widget']}; color:{PALETTE['text_primary']}; "
            f"border:1px solid {PALETTE['border_bright']}; border-radius:3px; "
            f"font-size:11px; padding:2px 6px; }}"
        )
        rl.addWidget(self._speed_combo)

        vl.addLayout(rl)
        dk.setWidget(w)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dk)
        self._scrubber_dock = dk

        # ── playback timer ────────────────────────────────────────────────
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._play_tick)
        self._is_playing = False

    # ── Status Bar ─────────────────────────────────────────────────────────
    def _build_statusbar(self):
        self.status_bar = AmorphousStatusBar(self); self.setStatusBar(self.status_bar)

    # ── Toolbar ────────────────────────────────────────────────────────────
    def _build_toolbar(self):
        tb = QToolBar("Main Toolbar"); tb.setIconSize(QSize(16,16)); tb.setMovable(False)
        self.addToolBar(tb)
        for label, tip, hdlr in [
            ("📂  Open",    "Open file",       self._open_file),
            ("💾  Save",    "Save session",    stub("Save Session")),
            (None,None,None),
            ("▶  Run g(r)", "Compute g(r)",   self._run_rdf),
            ("▶  Run MSD",  "Compute MSD",    self._run_msd),
            ("▶  Run S(q)", "Compute S(q)",   stub("Compute S(q)")),
            (None,None,None),
            ("⟳  Reset",   "Reset camera",   stub("Reset Camera")),
            ("📐  Box",     "Toggle box",     stub("Toggle Box")),
            (None,None,None),
            ("⚙  Settings","Preferences",    stub("Preferences")),
        ]:
            if label is None: tb.addSeparator()
            else:
                a = tb.addAction(label); a.setToolTip(tip); a.triggered.connect(hdlr)

    # ── File loading ───────────────────────────────────────────────────────
    def _open_file(self, checked=False):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Configuration / Trajectory File", "",
            "All Supported (*.dat *.xyz *.dump *.lammpstrj *.txt);;"
            "Amorphous DAT (*.dat);;XYZ Files (*.xyz);;"
            "LAMMPS Dump (*.dump *.lammpstrj);;All Files (*)"
        )
        if path: self._load_path(path)

    def _load_path(self, path: str):
        self.console.log_info(f"Reading: {Path(path).name}")
        try:
            traj = ConfigReader.read(path)
            if traj.n_frames == 0:
                raise ValueError("No valid frames found in file.")

            self._traj  = traj
            self._state = traj.frames[0]

            # Detect 2D system
            is_2d = traj.is_2d()
            self.viewport.viewport3d.set_is_2d(is_2d)

            # Set fixed global axis limits so viewport never jumps between frames
            if traj.global_lo is not None:
                self.viewport.viewport3d.set_global_bounds(traj.global_lo, traj.global_hi)

            # Wire up scrubber
            n = traj.n_frames
            self.traj_slider.setRange(0, max(0, n - 1))
            self.traj_slider.setValue(0)
            self._frame_spin.setRange(0, max(0, n - 1))
            self._frame_spin.setValue(0)
            self._of_label.setText(f"/ {n - 1}")
            self._ts_label.setText(f"⏱  t = {traj.timesteps[0]}")

            # Load frame 0 into viewport
            self._display_frame(0)

            self.explorer.update_state(self._state)
            self.vis_ctrl.update_legend(self._state)
            self.status_bar.update_state(self._state)

            L = self._state.box_lengths
            mode = "2D" if is_2d else "3D"
            self.console.log_ok(
                f"Loaded {traj.n_frames} frame{'s' if traj.n_frames > 1 else ''}  ·  "
                f"{self._state.n_atoms} atoms  ·  {self._state.n_types} types  ·  "
                f"box {L[0]:.3f}×{L[1]:.3f}×{L[2]:.3f} Å  ·  "
                f"ρ = {self._state.number_density:.5f} Å⁻³  ·  {mode} system"
            )
        except (ValueError, TypeError, FileNotFoundError, OSError) as e:
            self.console.log_err(f"Load failed: {e}")
            QMessageBox.critical(self, "Load Error", str(e))

    # ── Frame navigation ───────────────────────────────────────────────────
    def _display_frame(self, idx: int):
        """Switch viewport + state to frame `idx`. Does NOT update slider."""
        if self._traj is None or idx < 0 or idx >= self._traj.n_frames:
            return
        st  = self._traj.frames[idx]
        ts  = self._traj.timesteps[idx]
        self._state = st
        self._ts_label.setText(f"⏱  t = {ts}")
        self.viewport.load_state(st, frame_idx=idx, timestep=ts)
        # If live RDF window is open, queue a recompute
        if (self._rdf_window is not None and
                self._rdf_window.isVisible() and
                self._rdf_params is not None):
            self._rdf_window.update_frame(st, idx, ts, self._rdf_params)

    def _on_frame_changed(self, val: int):
        """Called when the slider moves."""
        # Temporarily block spin to avoid mutual recursion
        self._frame_spin.blockSignals(True)
        self._frame_spin.setValue(val)
        self._frame_spin.blockSignals(False)
        self._display_frame(val)

    def _on_spin_changed(self, val: int):
        """Called when the frame spinbox changes."""
        self.traj_slider.blockSignals(True)
        self.traj_slider.setValue(val)
        self.traj_slider.blockSignals(False)
        self._display_frame(val)

    def _jump_to(self, idx: int):
        idx = max(0, min(idx, self._traj.n_frames - 1 if self._traj else 0))
        self.traj_slider.setValue(idx)   # triggers _on_frame_changed

    def _step(self, delta: int):
        cur = self.traj_slider.value()
        self._jump_to(cur + delta)

    def _toggle_play(self):
        if self._is_playing:
            self._is_playing = False
            self._play_timer.stop()
            self._btn_play.setText("▶  Play")
        else:
            if self._traj is None or self._traj.n_frames < 2:
                return
            self._is_playing = True
            self._btn_play.setText("⏸  Pause")
            self._update_play_interval()
            self._play_timer.start()

    def _update_play_interval(self):
        speeds = {"× ½": 2.0, "× 1": 1.0, "× 2": 0.5, "× 5": 0.2, "× 10": 0.1}
        label  = self._speed_combo.currentText()
        factor = speeds.get(label, 1.0)
        interval = int(100 * factor)   # base 100 ms → 10 fps at ×1
        self._play_timer.setInterval(interval)

    def _play_tick(self):
        if self._traj is None:
            self._toggle_play(); return
        cur  = self.traj_slider.value()
        nxt  = cur + 1
        if nxt >= self._traj.n_frames:
            nxt = 0   # loop
        self.traj_slider.setValue(nxt)
        self._update_play_interval()   # respect speed changes mid-play

    # ── RDF — parameter dialog → worker thread → plot window ──────────────
    def _run_rdf(self, checked=False):
        if self._state is None or not self._state.is_loaded:
            QMessageBox.warning(self, "No Data",
                                "Please load a configuration file first.")
            return

        dlg = RDFParamDialog(self._state, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        params = dlg.get_params()
        self.console.log_info(
            f"Computing g(r)  r_max={params['r_max']:.3f} Å  "
            f"Δr={params['dr']:.3f} Å  PBC={'on' if params['use_pbc'] else 'off'}"
        )

        # Show progress bar
        self.status_bar.st.setText("  Computing g(r)…")
        self.status_bar.st.setStyleSheet(f"color:{PALETTE['accent_amber']};font-size:11px;")
        self.status_bar.pb.setVisible(True)
        self.status_bar.pb.setValue(0)

        # Spin up background thread
        self._rdf_thread = QThread()
        self._rdf_worker = RDFWorker(self._state, params)
        self._rdf_worker.moveToThread(self._rdf_thread)

        self._rdf_thread.started.connect(self._rdf_worker.run)
        self._rdf_worker.progress.connect(self.status_bar.pb.setValue)
        self._rdf_worker.finished.connect(lambda res: self._on_rdf_done(res, params))
        self._rdf_worker.error.connect(self._on_rdf_error)
        self._rdf_worker.finished.connect(self._rdf_thread.quit)
        self._rdf_worker.error.connect(self._rdf_thread.quit)
        self._rdf_thread.finished.connect(self._rdf_thread.deleteLater)

        self._rdf_thread.start()

    def _on_rdf_done(self, result: dict, params: dict):
        self.status_bar.pb.setVisible(False)
        self.status_bar.pb.setValue(0)
        self.status_bar.st.setText("  Ready")
        self.status_bar.st.setStyleSheet(f"color:{PALETTE['accent_green']};font-size:11px;")

        r     = result['r']
        g     = result['g_total']
        pk    = int(np.argmax(g))
        n_tot = result['n_total']

        self.console.log_ok(
            f"g(r) done — {len(r)} bins  ·  "
            f"1st peak: r = {r[pk]:.3f} Å  g = {g[pk]:.3f}  ·  "
            f"n(r_peak) = {n_tot[pk]:.2f}"
        )

        # Store params so scrubber can trigger live updates
        self._rdf_params = params

        # Determine which frame this was computed for
        frame_idx = self.traj_slider.value() if self._traj else 0
        timestep  = (self._traj.timesteps[frame_idx]
                     if self._traj else 0)

        # Open or update the RDF pop-up window
        if self._rdf_window is not None and self._rdf_window.isVisible():
            self._rdf_window.update_result(result, params, frame_idx, timestep)
        else:
            self._rdf_window = RDFPlotWindow(
                result, params,
                filename    = self._state.filename if self._state else "",
                frame_idx   = frame_idx,
                timestep    = timestep,
                is_live     = (self._traj is not None and self._traj.is_multi),
                parent      = self,
            )
            self._rdf_window.show()

    def _on_rdf_error(self, msg: str):
        self.status_bar.pb.setVisible(False)
        self.status_bar.st.setText("  Error")
        self.status_bar.st.setStyleSheet(f"color:{PALETTE['accent_red']};font-size:11px;")
        self.console.log_err(f"g(r) failed: {msg}")
        QMessageBox.critical(self, "g(r) Error", msg)

    # ── MSD ────────────────────────────────────────────────────────────────
    def _run_msd(self, checked=False):
        if self._traj is None or self._traj.n_frames < 2:
            QMessageBox.warning(self, "No Trajectory",
                                "Please load a multi-frame trajectory first.")
            return

        dlg = MSDParamDialog(self._traj, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        params = dlg.get_params()
        self.console.log_info(
            f"Computing MSD  max_lag={params['max_lag']} frames  "
            f"PBC={'on' if params['use_pbc'] else 'off'}"
        )

        self.status_bar.st.setText("  Computing MSD…")
        self.status_bar.st.setStyleSheet(f"color:{PALETTE['accent_amber']};font-size:11px;")
        self.status_bar.pb.setVisible(True)
        self.status_bar.pb.setValue(0)

        self._msd_thread = QThread()
        self._msd_worker = MSDWorker(self._traj, params)
        self._msd_worker.moveToThread(self._msd_thread)

        self._msd_thread.started.connect(self._msd_worker.run)
        self._msd_worker.progress.connect(self.status_bar.pb.setValue)
        self._msd_worker.finished.connect(lambda res: self._on_msd_done(res, params))
        self._msd_worker.error.connect(self._on_msd_error)
        self._msd_worker.finished.connect(self._msd_thread.quit)
        self._msd_worker.error.connect(self._msd_thread.quit)
        self._msd_thread.finished.connect(self._msd_thread.deleteLater)
        self._msd_thread.start()

    def _on_msd_done(self, result: dict, params: dict):
        self.status_bar.pb.setVisible(False)
        self.status_bar.pb.setValue(0)
        self.status_bar.st.setText("  Ready")
        self.status_bar.st.setStyleSheet(f"color:{PALETTE['accent_green']};font-size:11px;")

        D   = result['D']
        tau = result['tau']
        msd = result['msd_total']
        self.console.log_ok(
            f"MSD done — {result['max_lag']} lag times  ·  "
            f"max ⟨Δr²⟩ = {msd[-1]:.3f} Å²  ·  "
            f"D ≈ {D:.4e} Å²/step"
        )

        win = MSDPlotWindow(
            result, params,
            filename = self._state.filename if self._state else "",
            parent   = self,
        )
        win.show()

    def _on_msd_error(self, msg: str):
        self.status_bar.pb.setVisible(False)
        self.status_bar.st.setText("  Error")
        self.status_bar.st.setStyleSheet(f"color:{PALETTE['accent_red']};font-size:11px;")
        self.console.log_err(f"MSD failed: {msg}")
        QMessageBox.critical(self, "MSD Error", msg)

    # ── Menu Bar ───────────────────────────────────────────────────────────
    def _build_menubar(self):
        mb = self.menuBar()

        # FILE
        fm = mb.addMenu("&File")
        self._a(fm,"Open Configuration…","Ctrl+O",self._open_file)
        self._a(fm,"Open LAMMPS Data File…","",stub("Open LAMMPS Data"))
        self._a(fm,"Open GROMACS Data File…","",stub("Open GROMACS Data"))
        self._a(fm,"Open XYZ File…","",stub("Open XYZ"))
        self._a(fm,"Open VASP POSCAR/OUTCAR…","",stub("Open VASP"))
        self._a(fm,"Open NetCDF Trajectory…","",stub("Open NetCDF"))
        fm.addSeparator()
        rc=fm.addMenu("  Recent Files"); rc.addAction("(empty)").setEnabled(False)
        fm.addSeparator()
        self._a(fm,"Save Session…","Ctrl+S",stub("Save Session"))
        self._a(fm,"Load Session…","",stub("Load Session"))
        fm.addSeparator()
        ex=fm.addMenu("  Export")
        self._a(ex,"Export Plot (PNG/SVG)…","",stub("Export Plot"))
        self._a(ex,"Export Data (CSV)…","",stub("Export CSV"))
        self._a(ex,"Export Data (HDF5)…","",stub("Export HDF5"))
        fm.addSeparator()
        self._a(fm,"Preferences…","Ctrl+,",stub("Preferences"))
        fm.addSeparator()
        self._a(fm,"Quit","Ctrl+Q",lambda:QApplication.instance().quit())

        # VIEW
        vm=mb.addMenu("&View")
        self._a(vm,"Reset Camera","",stub("Reset Camera"))
        self._a(vm,"Zoom In","Ctrl++",stub("Zoom In"))
        self._a(vm,"Zoom Out","Ctrl+-",stub("Zoom Out"))
        vm.addSeparator()
        pg=QActionGroup(self)
        for lb in ("Perspective","Orthographic"):
            a=QAction(lb,self,checkable=True); a.triggered.connect(stub(lb)); pg.addAction(a); vm.addAction(a)
        vm.actions()[-2].setChecked(True)
        vm.addSeparator()
        rm=vm.addMenu("  Render Mode")
        for m in ("Ball-and-Stick","Space-Filling (VDW)","Wireframe","Points"):
            self._a(rm,m,"",stub(f"Render: {m}"))
        vm.addSeparator()
        cb=vm.addMenu("  Colour Atoms By")
        for f in ("By Type","By Atom ID","By Z Depth","Velocity Magnitude",
                  "Potential Energy","Coordination Number","Charge","Custom…"):
            self._a(cb,f,"",stub(f"Colour by {f}"))
        vm.addSeparator()
        self._a(vm,"Show/Hide Simulation Box","",stub("Toggle Box"))
        self._a(vm,"Show/Hide Bonds","",stub("Toggle Bonds"))
        self._a(vm,"Show/Hide Axes","",stub("Toggle Axes"))

        # PREPROCESSING
        pp=mb.addMenu("&Preprocessing")
        io=pp.addMenu("  File Conversion")
        for s in ["LAMMPS → XYZ","XYZ → LAMMPS dump","Merge Trajectory Files…",
                  "Extract Frame Range…","Thin / Stride Trajectory…"]:
            self._a(io,s,"",stub(s))
        bx=pp.addMenu("  Simulation Box")
        for s in ["Set Box Vectors (manual)…","Replicate Supercell…","Trim to Box / Apply PBC…",
                  "Rescale Box Volume…","Tilt Correction (LAMMPS xy/xz/yz)…"]:
            self._a(bx,s,"",stub(s))
        at=pp.addMenu("  Atom / Species")
        for s in ["Rename Atom Types…","Add / Remove Species Filter…","Set Masses (AMU)…",
                  "Assign Charges…","Delete Atoms by Criterion…"]:
            self._a(at,s,"",stub(s))
        cr=pp.addMenu("  Coordinates")
        for s in ["Centre System on CoM…","Translate System…","Rotate System…",
                  "Unwrap PBC Trajectories…","Align to Reference Frame…"]:
            self._a(cr,s,"",stub(s))
        tk=pp.addMenu("  Thermostat Checks")
        for s in ["Check Temperature Drift…","Check Pressure Tensor…","Check Energy Conservation…"]:
            self._a(tk,s,"",stub(s))

        # STRUCTURAL ANALYSIS
        sa=mb.addMenu("&Structural Analysis")
        self._a(sa,"Radial Distribution Function g(r)…","F2", self._run_rdf)
        self._a(sa,"Partial RDF g_αβ(r)…","",stub("Partial RDF"))
        self._a(sa,"Running Coordination Number n(r)…","",stub("n(r)"))
        sa.addSeparator()
        self._a(sa,"Static Structure Factor S(q)…","F3",stub("S(q)"))
        self._a(sa,"Partial Structure Factor S_αβ(q)…","",stub("Partial S(q)"))
        self._a(sa,"Neutron / X-ray Diffraction Pattern…","",stub("Diffraction"))
        sa.addSeparator()
        self._a(sa,"Bond Angle Distribution BAD(θ)…","",stub("BAD"))
        self._a(sa,"Dihedral Angle Distribution…","",stub("Dihedral"))
        self._a(sa,"Bond Length Distribution…","",stub("Bond Lengths"))
        sa.addSeparator()
        self._a(sa,"Voronoi Tessellation…","",stub("Voronoi"))
        self._a(sa,"Common Neighbour Analysis (CNA)…","",stub("CNA"))
        self._a(sa,"Polyhedral Template Matching (PTM)…","",stub("PTM"))
        self._a(sa,"Steinhardt Bond Order Parameters Q_l…","",stub("Steinhardt Ql"))
        sa.addSeparator()
        self._a(sa,"Pair Energy Distribution…","",stub("Pair Energy"))
        self._a(sa,"Angular 3-Body Correlation g3(r,θ)…","",stub("g3"))

        # DYNAMICAL ANALYSIS
        da=mb.addMenu("&Dynamical Analysis")
        self._a(da,"Mean Squared Displacement MSD(t)…","F4",stub("MSD"))
        self._a(da,"Self-Diffusion Coefficient D…","",stub("Diffusion D"))
        self._a(da,"Non-Gaussian Parameter α₂(t)…","",stub("Alpha2"))
        da.addSeparator()
        self._a(da,"Velocity Autocorrelation VACF(t)…","",stub("VACF"))
        self._a(da,"Vibrational Density of States VDOS(ω)…","",stub("VDOS"))
        da.addSeparator()
        self._a(da,"Van Hove Function G(r,t)…","",stub("Van Hove"))
        self._a(da,"Intermediate Scattering F(q,t)…","",stub("F(q,t)"))
        self._a(da,"Dynamic Structure Factor S(q,ω)…","",stub("S(q,w)"))
        da.addSeparator()
        self._a(da,"Stress Autocorrelation & Viscosity…","",stub("Viscosity"))
        self._a(da,"Heat Flux Autocorrelation & κ…","",stub("Thermal κ"))
        self._a(da,"Rotational Dynamics C_l(t)…","",stub("Rotational"))
        da.addSeparator()
        self._a(da,"Cage Analysis (Rattler Detection)…","",stub("Cage Analysis"))
        self._a(da,"Dynamic Heterogeneity Map…","",stub("Heterogeneity"))
        self._a(da,"Mode-Coupling Theory Fit…","",stub("MCT Fit"))

        # THERMODYNAMICS
        th=mb.addMenu("&Thermodynamics")
        for s in ["Temperature Profile…","Pressure Tensor Components…","Equation of State  P–V–T…",
                  None,"Heat Capacity  Cᵥ / Cₚ…","Thermal Expansion Coefficient α…",
                  "Isothermal Compressibility κT…",None,
                  "Enthalpy  H(T)…","Glass Transition Tg Detection…","Fictive Temperature  Tf…",
                  None,"Free Energy (TI / FEP)…"]:
            if s is None: th.addSeparator()
            else: self._a(th,s,"",stub(s))

        # POLYMER
        pm=mb.addMenu("&Polymer / Soft Matter")
        for s in ["Chain End-to-End Distance  ⟨R²⟩…","Radius of Gyration  Rg(t)…",
                  "Bond Autocorrelation  P₂(t)…","Rouse Mode Analysis…",None,
                  "Density Profile  ρ(z)…","Interface / Surface Tension…",
                  "Order Parameter S₂ (liquid crystal)…",None,
                  "Cluster Analysis  (Aggregate Detection)…","Microphase Separation Map…",
                  "Entanglement Analysis  Z1/Z2…"]:
            if s is None: pm.addSeparator()
            else: self._a(pm,s,"",stub(s))

        # NETWORK
        na=mb.addMenu("&Network Analysis")
        for s in ["Build Bond Network…","Ring Statistics…","Connectivity Distribution  P(n)…",
                  None,"Shortest Path Lengths…","Network Rigidity (Maxwell Criterion)…",
                  "Intermediate Range Order Q³/Q⁴…",None,
                  "Percolation Threshold Analysis…","Fractal Dimension  df…"]:
            if s is None: na.addSeparator()
            else: self._a(na,s,"",stub(s))

        # SIMULATION SETUP
        ss=mb.addMenu("&Simulation Setup")
        for s in ["Generate Random Configuration…","Build Crystal Lattice…",
                  "Build Amorphous Cell (melt-quench)…",None,
                  "Generate LAMMPS Input Script…","Generate LAMMPS Data File…",
                  "Estimate Finite-Size Effects…"]:
            if s is None: ss.addSeparator()
            else: self._a(ss,s,"",stub(s))
        pt=ss.addMenu("  Interatomic Potentials")
        for p in ["Lennard-Jones","Buckingham","EAM / FS","Tersoff","ReaxFF","Custom…"]:
            self._a(pt,p,"",stub(f"Potential: {p}"))

        # DIAGNOSTICS
        di=mb.addMenu("&Diagnostics")
        for s in ["Validate Trajectory Integrity…","Check Memory Layout of Arrays…",
                  "Check PBC Consistency…","Benchmark C++ Kernel Speed…",None,
                  "Radial Sum Rule  (∫ρg(r)4πr²dr = N−1)…","S(q=0) Compressibility Check…",
                  "MSD Linearity Test (Einstein regime)…",None,
                  "Profile Analysis Performance…","GPU Availability Check…","OpenMP Thread Count…"]:
            if s is None: di.addSeparator()
            else: self._a(di,s,"",stub(s))

        # TOOLS
        to=mb.addMenu("&Tools")
        for s in ["Unit Converter…","Periodic Table Reference…",
                  "Fit Exponential / Stretched-Exp…","Smooth / Filter Data…",None,
                  "Python Console…","Batch Analysis Wizard…","Plugin Manager…"]:
            if s is None: to.addSeparator()
            else: self._a(to,s,"Ctrl+`" if "Console" in s else "",stub(s))

        # HELP
        hm=mb.addMenu("&Help")
        self._a(hm,"Documentation…","F1",stub("Open Docs"))
        self._a(hm,"Physics Reference — g(r)…","",stub("g(r) Reference"))
        self._a(hm,"Physics Reference — S(q)…","",stub("S(q) Reference"))
        self._a(hm,"Physics Reference — MSD/Diffusion…","",stub("MSD Reference"))
        hm.addSeparator()
        self._a(hm,"Keyboard Shortcuts…","",stub("Shortcuts"))
        self._a(hm,"Report a Bug…","",stub("Report Bug"))
        self._a(hm,"Check for Updates…","",stub("Check Updates"))
        hm.addSeparator()
        self._a(hm,"About Amorphous…","",self._about)

    def _a(self, menu, text, shortcut, handler):
        act = QAction(text, self)
        if shortcut: act.setShortcut(shortcut)
        act.triggered.connect(handler)
        menu.addAction(act); return act

    def _about(self, checked=False):
        dlg = QMessageBox(self); dlg.setWindowTitle("About Amorphous")
        dlg.setStyleSheet(STYLESHEET + "QMessageBox{min-width:460px;}")
        dlg.setText(f"""
<div style='font-family:Consolas;'>
<span style='font-size:20px;color:{PALETTE['accent_cyan']};'>Amorphous</span>
<span style='font-size:13px;color:{PALETTE['text_secondary']};'>&nbsp;v0.0.1</span>
<hr style='border:1px solid {PALETTE['border']};'>
<p style='color:{PALETTE['text_primary']};font-size:12px;line-height:1.6'>
High-performance structural and dynamical analysis<br>of soft matter and amorphous systems.
</p>
<p style='color:{PALETTE['text_secondary']};font-size:11px;'>
Backend &nbsp;·&nbsp; C++17 + OpenMP<br>
Interface&nbsp;·&nbsp; PyQt6 + Matplotlib (FigureCanvasQTAgg)<br>
Bridge &nbsp;&nbsp;·&nbsp; pybind11 · zero-copy float64 NumPy arrays<br>
Formats &nbsp;·&nbsp; Amorphous .dat · XYZ · LAMMPS dump
</p>
</div>""")
        dlg.exec()


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Amorphous")

    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window,          hex_to_qcolor(PALETTE['bg_deep']))
    pal.setColor(QPalette.ColorRole.WindowText,      hex_to_qcolor(PALETTE['text_primary']))
    pal.setColor(QPalette.ColorRole.Base,            hex_to_qcolor(PALETTE['bg_panel']))
    pal.setColor(QPalette.ColorRole.AlternateBase,   hex_to_qcolor(PALETTE['bg_widget']))
    pal.setColor(QPalette.ColorRole.Text,            hex_to_qcolor(PALETTE['text_primary']))
    pal.setColor(QPalette.ColorRole.Button,          hex_to_qcolor(PALETTE['bg_widget']))
    pal.setColor(QPalette.ColorRole.ButtonText,      hex_to_qcolor(PALETTE['text_primary']))
    pal.setColor(QPalette.ColorRole.Highlight,       hex_to_qcolor(PALETTE['bg_selected']))
    pal.setColor(QPalette.ColorRole.HighlightedText, hex_to_qcolor(PALETTE['accent_cyan']))
    app.setPalette(pal)
    app.setStyleSheet(STYLESHEET)

    win = AmorphousMainWindow()
    if len(sys.argv) > 1:
        win._load_path(sys.argv[1])
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
