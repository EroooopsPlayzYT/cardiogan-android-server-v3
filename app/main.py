from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.widget import Widget
from kivy.uix.label import Label
from kivy.graphics import Line, Color
from kivy.network.urlrequest import UrlRequest
from kivy.clock import Clock
import json
import math

class GraphWidget(Widget):
    def __init__(self, **kwargs):
        super(GraphWidget, self).__init__(**kwargs)
        self.ecg_data = []

    def draw_signal(self, data):
        self.ecg_data = data
        self.trigger_redraw()

    def trigger_redraw(self, *args):
        self.canvas.clear()
        if not self.ecg_data:
            return

        with self.canvas:
            Color(0.2, 0.8, 0.2) # Clinical green ECG line
            
            max_val = max(self.ecg_data)
            min_val = min(self.ecg_data)
            range_val = max_val - min_val if max_val != min_val else 1
            
            x_step = self.width / max(1, (len(self.ecg_data) - 1))
            
            points = []
            for i, val in enumerate(self.ecg_data):
                x = self.x + (i * x_step)
                # Normalize Y and fit within 80% of widget height
                normalized_y = (val - min_val) / range_val
                y = self.y + (normalized_y * self.height * 0.8) + (self.height * 0.1)
                points.extend([x, y])
                
            Line(points=points, width=1.5)

    def on_size(self, *args):
        # Redraw when window resizes
        if self.ecg_data:
            self.trigger_redraw()
            
    def on_pos(self, *args):
        if self.ecg_data:
            self.trigger_redraw()

class PPGECGApp(App):
    def build(self):
        # Pointing to the live, publicly forwarded GitHub Codespace port
        self.server_url = "https://studious-space-enigma-45w6794w65qc76vj-8000.app.github.dev/predict" 

        layout = BoxLayout(orientation='vertical', padding=10, spacing=10)
        
        self.title_label = Label(
            text="CardioPPG: Cloud AI Converter",
            size_hint_y=0.1,
            font_size='20sp',
            bold=True
        )
        
        self.graph = GraphWidget(size_hint_y=0.7)
        
        self.status_label = Label(text="Ready to send PPG data to AI Server.", size_hint_y=0.1)
        
        self.btn = Button(
            text="Send Fake PPG & Get ECG",
            size_hint_y=0.1,
            background_color=(0.1, 0.5, 0.8, 1)
        )
        self.btn.bind(on_press=self.request_ecg)

        layout.add_widget(self.title_label)
        layout.add_widget(self.graph)
        layout.add_widget(self.status_label)
        layout.add_widget(self.btn)
        
        return layout

    def request_ecg(self, instance):
        self.status_label.text = "Sending PPG data to server..."
        self.btn.disabled = True
        
        # Create 300 data points of mock "PPG" (a simple sine wave)
        mock_ppg = [math.sin(i * 0.1) for i in range(300)]
        
        payload = json.dumps({"ppg_signal": mock_ppg})
        headers = {'Content-type': 'application/json', 'Accept': 'application/json'}
        
        UrlRequest(
            url=self.server_url,
            req_body=payload,
            req_headers=headers,
            on_success=self.on_success,
            on_failure=self.on_error,
            on_error=self.on_error,
            timeout=5
        )

    def on_success(self, req, result):
        self.status_label.text = "Success! Drew Clinical ECG from AI."
        self.btn.disabled = False
        ecg_data = result.get("ecg_signal", [])
        self.graph.draw_signal(ecg_data)

    def on_error(self, req, error):
        self.status_label.text = "Error connecting to server. Is it running?"
        self.btn.disabled = False

if __name__ == '__main__':
    PPGECGApp().run()
