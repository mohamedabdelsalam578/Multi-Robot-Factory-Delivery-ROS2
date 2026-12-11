"""Offscreen interaction checks. Uses a fake transport and never starts ROS or Gazebo."""
import os
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import pytest
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QComboBox, QPushButton

from factory_bot.dashboard import Dashboard, BRAND, preview
from factory_bot.dashboard_state import DashboardState


class Bridge:
    def __init__(self):self.requests=[];self.cameras=[]
    def request(self,kind,payload):self.requests.append((kind,payload))
    def set_camera(self,robot):self.cameras.append(robot)
    def stop(self):pass
    def join(self,timeout=None):pass


@pytest.fixture
def window():
    app=QApplication.instance() or QApplication([])
    share=Path(os.environ.get('FACTORY_DASHBOARD_ASSETS',Path(__file__).resolve().parents[1]))
    state=DashboardState();preview(state,share);state.preview=False
    bridge=Bridge();w=Dashboard(share,state,bridge);w.timer.stop()
    yield app,w,bridge
    w.close();app.processEvents()


def test_rebrand_and_existing_dispatch_camera_queue_are_preserved(window):
    app,w,bridge=window
    assert w.windowTitle()==BRAND
    w.submit_inline()
    kind, payload = bridge.requests[-1]
    assert kind == 'delivery'
    assert {k: payload[k] for k in ('pickup', 'dropoff', 'priority')} == {
        'pickup': 'STORES', 'dropoff': 'ASSEMBLY_A', 'priority': 'routine'}
    assert isinstance(payload.get('uid'), str) and len(payload['uid']) == 12
    w.select_robot('robot2');assert bridge.cameras[-1]=='robot2'
    w.set_page(1);assert bridge.cameras[-1] is None
    w.set_page(0);assert bridge.cameras[-1]=='robot2'
    assert w.queue_table.rowCount()==1
    assert w.active_table.item(0,6).text()=='A*'
    assert w.active_table.item(0,7).text()=='Pure pursuit'


@pytest.mark.parametrize('mode', ['pid', 'double_dqn', 'ppo', 'pso', 'double_dqn_c', 'ppo_c', 'pso_c',
                                  'double_dqn_rust', 'ppo_rust', 'pso_rust', 'gap', 'hybrid_ppo_c'])
def test_settings_dialog_sends_parameters_and_does_not_replace_active_routes(window, mode):
    app,w,bridge=window;checked=[]
    def choose():
        d=QApplication.activeModalWidget()
        a=d.findChild(QComboBox,'navigation_algorithm');c=d.findChild(QComboBox,'navigation_controller')
        a.setCurrentIndex(a.findData('dijkstra'));c.setCurrentIndex(c.findData(mode))
        apply=d.findChild(QPushButton,'apply_navigation');checked.append(apply.isEnabled());apply.click()
        d.accept()
    QTimer.singleShot(30,choose);w.navigation_dialog()
    assert checked==[True]
    assert bridge.requests==[('navigation_settings',{'algorithm':'dijkstra','controller':mode})]
    assert w.active_table.item(0,6).text()=='A*'  # current route telemetry stays authoritative


def test_preview_disables_parameter_application(window):
    app,w,bridge=window;w.state.preview=True;enabled=[]
    def inspect():
        d=QApplication.activeModalWidget();enabled.append(d.findChild(QPushButton,'apply_navigation').isEnabled());d.accept()
    QTimer.singleShot(30,inspect);w.navigation_dialog()
    assert enabled==[False] and not bridge.requests


def test_three_robot_state_routes_and_camera_are_selectable(window):
    app,w,bridge=window
    assert w.robotbox.count()==3 and not w.robot_cards['robot3'][0].isHidden()
    w.select_robot('robot3');assert bridge.cameras[-1]=='robot3'
    assert w.map.snapshot['values']['/robot3/plan']
    assert w.metrics['moving'].suffix.text()=='/ 3'


def test_two_robot_telemetry_restores_two_cards_camera_choices_and_metrics(window):
    app,w,bridge=window
    w.select_robot('robot3')
    fleet=w.state.snapshot()['values']['/fleet/state'];fleet['robots'].pop('robot3')
    w.state.update('/fleet/state',fleet);w.refresh()
    assert w.robotbox.count()==2 and w.robot_cards['robot3'][0].isHidden()
    assert not w.robot_cards['robot1'][0].isHidden() and not w.robot_cards['robot2'][0].isHidden()
    assert w.robot_legend['robot3'].isHidden() and w.metrics['moving'].suffix.text()=='/ 2'
    assert bridge.cameras[-1]=='robot1'
    w.select_robot('robot2');assert bridge.cameras[-1]=='robot2'


def test_green_dashboard_thumbnail_is_hue_shifted_asset(window):
    from factory_bot.dashboard import robot_pixmap
    import numpy as np
    _,w,_=window
    assert (w.share/'models/dashboard/robot_green.png').is_file()
    def pixels(robot):
        image=robot_pixmap(w.share,robot).toImage().convertToFormat(17)  # RGBA8888
        pointer=image.bits();pointer.setsize(image.byteCount())
        return np.frombuffer(pointer,dtype=np.uint8).reshape(image.height(),image.width(),4).copy()
    amber,green=pixels('robot2'),pixels('robot3')
    assert not np.array_equal(amber,green)
    opaque=green[:,:,3]>240
    assert green[:,:,1][opaque].mean()>green[:,:,0][opaque].mean()


def test_overview_robot_cards_fit_1000px_with_three_and_two_unchanged(window):
    app,w,bridge=window
    three=w.pages.widget(0).widget().minimumSizeHint().width()
    assert three<=1000
    share=w.share
    state=DashboardState(('robot1','robot2'));preview(state,share);state.preview=False
    w2=Dashboard(share,state,Bridge());w2.timer.stop()
    two=w2.pages.widget(0).widget().minimumSizeHint().width()
    assert two<=1000 and two<=three
    assert not w2.robot_cards['robot1'][0].isHidden() and not w2.robot_cards['robot2'][0].isHidden()
    assert w2.robot_cards['robot3'][0].isHidden()
    w2.close();app.processEvents()


def test_overview_three_robot_cards_one_row_no_scroll_at_1440x960(window):
    """Regressions from the Assignment 2 2-column robot grid: one row, page fits."""
    from PyQt5.QtWidgets import QScrollArea
    app,w,_=window
    w.resize(1440,960);w.show();app.processEvents();w.refresh();app.processEvents()
    cards=[w.robot_cards[r][0] for r in ('robot1','robot2','robot3')]
    assert all(c.isVisible() for c in cards)
    ys={c.mapTo(w,c.rect().topLeft()).y() for c in cards}
    assert len(ys)==1
    widths=sorted({c.width() for c in cards})
    assert max(widths)-min(widths)<=1 and min(widths)>200
    left=w.pages.widget(0).widget().layout().itemAt(0).widget()
    left_right=left.mapTo(w,left.rect().topRight()).x()
    assert all(c.mapTo(w,c.rect().topRight()).x()<=left_right+1 for c in cards)
    scroll=w.pages.widget(0)
    assert isinstance(scroll,QScrollArea) and scroll.verticalScrollBar().maximum()==0
    leftbox=left.layout();activity=leftbox.itemAt(leftbox.count()-1).widget()
    assert activity.mapTo(w,activity.rect().bottomLeft()).y()<=w.height()
