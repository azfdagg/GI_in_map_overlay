"""Цвета, шрифты и QSS для оверлея."""

COLORS = {
    "bg": "#0d1117",
    "panel": "#141a24",
    "panel_alt": "#1b2330",
    "border": "#2a3444",
    "text": "#e6edf3",
    "muted": "#8b98a9",
    "accent": "#4db8ff",
    "green": "#3ddc84",
    "yellow": "#ffd166",
    "red": "#ff6b6b",
    "purple": "#b39dff",
}

HUD_QSS = """
QLabel#hudRoot {
    background: transparent;
}
QFrame#card {
    background: rgba(13, 17, 23, 224);
    border: 1px solid rgba(77, 184, 255, 70);
    border-radius: 10px;
}
QFrame#panel {
    background: rgba(20, 26, 36, 240);
    border: 1px solid rgba(77, 184, 255, 90);
    border-radius: 10px;
}
QPushButton {
    background: #1f2a3a;
    color: #e6edf3;
    border: 1px solid #33445c;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
}
QPushButton:hover {
    background: #27364b;
    border-color: #4db8ff;
}
QPushButton:pressed {
    background: #16202d;
}
QPushButton#primary {
    background: #1f6feb;
    border-color: #3b8bff;
    font-weight: bold;
}
QPushButton#primary:hover {
    background: #2b7fff;
}
QPushButton#danger {
    background: #5a1f24;
    border-color: #a33a42;
}
QPushButton#danger:hover {
    background: #7a2a31;
}
QLabel#sectionTitle {
    color: #8b98a9;
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 0.4px;
}
"""

WINDOW_QSS = """
QWidget {
    background: #0d1117;
    color: #e6edf3;
    font-size: 12px;
}
QLineEdit, QTextEdit, QComboBox, QSpinBox {
    background: #0a0e14;
    color: #e6edf3;
    border: 1px solid #2a3444;
    border-radius: 6px;
    padding: 6px 8px;
    selection-background-color: #1f6feb;
}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus {
    border-color: #4db8ff;
}
QListWidget, QTreeWidget {
    background: #0a0e14;
    color: #dbe5ef;
    border: 1px solid #2a3444;
    border-radius: 8px;
    outline: none;
}
QListWidget::item, QTreeWidget::item {
    padding: 5px 6px;
    border-radius: 4px;
}
QListWidget::item:selected, QTreeWidget::item:selected {
    background: #1f3350;
    color: #ffffff;
}
QListWidget::item:hover, QTreeWidget::item:hover {
    background: #16222f;
}
QTabWidget::pane {
    border: 1px solid #2a3444;
    border-radius: 8px;
    background: #0d1117;
    top: -1px;
}
QTabBar::tab {
    background: #141a24;
    color: #8b98a9;
    border: 1px solid #2a3444;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 12px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background: #1f2a3a;
    color: #ffffff;
    border-color: #4d7fb8;
}
QTabBar::tab:hover {
    color: #e6edf3;
}
QCheckBox {
    spacing: 7px;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
}
QMenu {
    background: #141a24;
    color: #e6edf3;
    border: 1px solid #2a3444;
    padding: 4px;
}
QMenu::item {
    padding: 6px 18px;
    border-radius: 4px;
}
QMenu::item:selected {
    background: #1f3350;
}
QPushButton {
    background: #1f2a3a;
    color: #e6edf3;
    border: 1px solid #33445c;
    border-radius: 6px;
    padding: 7px 10px;
}
QPushButton:hover {
    background: #27364b;
    border-color: #4db8ff;
}
QPushButton#primary {
    background: #1f6feb;
    border-color: #3b8bff;
    font-weight: bold;
}
QPushButton#primary:hover {
    background: #2b7fff;
}
QPushButton#danger {
    background: #5a1f24;
    border-color: #a33a42;
}
QLabel#title {
    font-size: 16px;
    font-weight: bold;
    color: #ffffff;
}
QLabel#sectionTitle {
    color: #8b98a9;
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 0.4px;
}
QLabel#muted {
    color: #8b98a9;
}
QFrame#hintBanner {
    background: rgba(13, 17, 23, 225);
    border: 1px solid rgba(77, 184, 255, 120);
    border-radius: 8px;
}
"""
