import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
import numpy as np
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
from matplotlib.collections import PatchCollection
import matplotlib.cm as cm
from datetime import datetime, timedelta
import json
import matplotlib as mpl

# Set style for better visuals
plt.style.use('seaborn-v0_8-darkgrid')
mpl.rcParams['font.size'] = 9
mpl.rcParams['figure.figsize'] = [16, 10]
mpl.rcParams['figure.dpi'] = 100

class KochiMetroVisualizer:
    """Visualize Kochi Metro Depot Layout and Train Positions"""
    
    def __init__(self, unified_data):
        """
        Initialize visualizer with unified train data
        
        Args:
            unified_data: List of unified train dictionaries
        """
        self.trains = unified_data
        self.fig = None
        self.ax = None
        
        # Kochi Metro Depot Constants (Muttom Yard)
        self.depot_dimensions = {
            'total_width': 800,  # meters
            'total_depth': 400,  # meters
            'mainline_offset': 50,  # meters from top edge
        }
        
        # Zone definitions
        self.zones = {
            'SERVICE': {'color': '#2E8B57', 'alpha': 0.3},  # SeaGreen
            'IBL': {'color': '#DC143C', 'alpha': 0.3},      # Crimson
            'STANDBY': {'color': '#4682B4', 'alpha': 0.3},  # SteelBlue
            'CLEANING': {'color': '#FFA500', 'alpha': 0.3}, # Orange
            'MAINLINE': {'color': '#696969', 'alpha': 0.5}  # DimGray
        }
        
        # Train status colors
        self.status_colors = {
            'excellent': '#00FF00',  # Green
            'good': '#ADFF2F',        # GreenYellow
            'fair': '#FFD700',        # Gold
            'limited': '#FF8C00',     # DarkOrange
            'blocked': '#FF0000',     # Red
            'available': '#32CD32',   # LimeGreen
            'in_ibl': '#DC143C',      # Crimson
            'standby': '#4682B4'      # SteelBlue
        }
    
    def create_depot_layout(self):
        """Create detailed Kochi Metro Depot layout"""
        self.fig, self.ax = plt.subplots(1, 2, figsize=(20, 10))
        
        # Subplot 1: Detailed Depot Layout
        ax1 = self.ax[0]
        ax1.set_title('KOCHI METRO - MUTTOM YARD DEPOT LAYOUT\n(Train Positions & Status)', 
                     fontsize=14, fontweight='bold', pad=20)
        
        # Draw main areas
        self._draw_mainline(ax1)
        self._draw_service_area(ax1)
        self._draw_ibl_area(ax1)
        self._draw_standby_area(ax1)
        self._draw_cleaning_area(ax1)
        self._draw_control_room(ax1)
        self._draw_shunting_yard(ax1)
        
        # Plot trains with detailed status
        self._plot_trains_detailed(ax1)
        
        # Add grid lines and labels
        ax1.set_xlim(0, self.depot_dimensions['total_width'])
        ax1.set_ylim(0, self.depot_dimensions['total_depth'])
        ax1.set_aspect('equal')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.set_xlabel('Distance (meters)', fontsize=10)
        ax1.set_ylabel('Distance (meters)', fontsize=10)
        
        # Subplot 2: Operational Status Dashboard
        ax2 = self.ax[1]
        ax2.set_title('OPERATIONAL STATUS DASHBOARD\n(Service Readiness & Constraints)', 
                     fontsize=14, fontweight='bold', pad=20)
        
        self._create_operational_dashboard(ax2)
        
        plt.tight_layout()
        return self.fig
    
    def _draw_mainline(self, ax):
        """Draw mainline connection"""
        # Mainline track
        mainline = Rectangle((100, 350), 600, 10, 
                           color=self.zones['MAINLINE']['color'],
                           alpha=self.zones['MAINLINE']['alpha'])
        ax.add_patch(mainline)
        
        # Mainline label
        ax.text(400, 365, 'MAINLINE TO ALUVA - PETTA CORRIDOR', 
               ha='center', va='bottom', fontsize=10, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9))
        
        # Draw tracks
        for i in range(5):
            track_y = 352 + i * 2
            ax.plot([120, 680], [track_y, track_y], 'k-', linewidth=1.5, alpha=0.5)
    
    def _draw_service_area(self, ax):
        """Draw service area (A-series bays)"""
        # Service area background
        service_area = Rectangle((50, 150), 300, 180,
                               color=self.zones['SERVICE']['color'],
                               alpha=self.zones['SERVICE']['alpha'])
        ax.add_patch(service_area)
        
        # Draw service bays (A01-A20)
        bay_width = 12
        bay_depth = 25
        bay_spacing = 4
        
        for i in range(20):
            row = i // 10
            col = i % 10
            
            x = 60 + col * (bay_width + bay_spacing)
            y = 160 + row * (bay_depth + bay_spacing)
            
            bay = Rectangle((x, y), bay_width, bay_depth,
                          facecolor='white', edgecolor='black', linewidth=0.5)
            ax.add_patch(bay)
            
            # Bay label
            bay_id = f"A{i+1:02d}"
            ax.text(x + bay_width/2, y + bay_depth/2, bay_id,
                   ha='center', va='center', fontsize=7, fontweight='bold')
            
            # Connect to service road
            ax.plot([x + bay_width/2, x + bay_width/2], [y + bay_depth, y + bay_depth + 10],
                   'k--', linewidth=0.5, alpha=0.3)
        
        # Service area label
        ax.text(200, 340, 'SERVICE AREA (A-Series)\nFast Turnout Zone', 
               ha='center', va='center', fontsize=10, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9))
        
        # Service road
        ax.plot([60, 60 + 9*(bay_width+bay_spacing) + bay_width], [170, 170], 
               'k-', linewidth=2, alpha=0.5)
    
    def _draw_ibl_area(self, ax):
        """Draw Inspection Bay Line (IBL) area"""
        # IBL area background
        ibl_area = Rectangle((400, 150), 200, 180,
                           color=self.zones['IBL']['color'],
                           alpha=self.zones['IBL']['alpha'])
        ax.add_patch(ibl_area)
        
        # Draw IBL bays (IBL_01 - IBL_05)
        bay_width = 30
        bay_depth = 30
        bay_spacing = 10
        
        for i in range(5):
            x = 410 + i * (bay_width + bay_spacing)
            y = 160
            
            bay = Rectangle((x, y), bay_width, bay_depth,
                          facecolor='white', edgecolor='black', linewidth=1)
            ax.add_patch(bay)
            
            # Bay label
            bay_id = f"IBL_{i+1:02d}"
            ax.text(x + bay_width/2, y + bay_depth/2, bay_id,
                   ha='center', va='center', fontsize=8, fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.9))
            
            # Maintenance equipment
            if i < 2:
                # Crane
                crane = Circle((x + bay_width/2, y + bay_depth - 5), 3,
                             facecolor='#FFD700', edgecolor='black', linewidth=1)
                ax.add_patch(crane)
            
            # Connect to service road
            ax.plot([x + bay_width/2, x + bay_width/2], [y + bay_depth, y + bay_depth + 20],
                   'k--', linewidth=1, alpha=0.5)
        
        # IBL label
        ax.text(500, 340, 'INSPECTION BAY LINE (IBL)\nMaintenance Zone', 
               ha='center', va='center', fontsize=10, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9))
    
    def _draw_standby_area(self, ax):
        """Draw standby area (B-series bays)"""
        # Standby area background
        standby_area = Rectangle((50, 10), 300, 120,
                               color=self.zones['STANDBY']['color'],
                               alpha=self.zones['STANDBY']['alpha'])
        ax.add_patch(standby_area)
        
        # Draw standby bays (B01-B15)
        bay_width = 15
        bay_depth = 20
        bay_spacing = 5
        
        for i in range(15):
            row = i // 5
            col = i % 5
            
            x = 60 + col * (bay_width + bay_spacing)
            y = 20 + row * (bay_depth + bay_spacing)
            
            bay = Rectangle((x, y), bay_width, bay_depth,
                          facecolor='white', edgecolor='black', linewidth=0.5)
            ax.add_patch(bay)
            
            # Bay label
            bay_id = f"B{i+1:02d}"
            ax.text(x + bay_width/2, y + bay_depth/2, bay_id,
                   ha='center', va='center', fontsize=7)
        
        # Standby area label
        ax.text(200, 140, 'STANDBY AREA (B-Series)\nOverflow & Reserve', 
               ha='center', va='center', fontsize=10, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9))
    
    def _draw_cleaning_area(self, ax):
        """Draw cleaning and detailing area"""
        # Cleaning area
        cleaning_area = Rectangle((400, 10), 200, 120,
                                color=self.zones['CLEANING']['color'],
                                alpha=self.zones['CLEANING']['alpha'])
        ax.add_patch(cleaning_area)
        
        # Cleaning bays
        for i in range(4):
            x = 410 + i * 45
            y = 20
            
            bay = Rectangle((x, y), 40, 30,
                          facecolor='white', edgecolor='black', linewidth=0.5)
            ax.add_patch(bay)
            
            # Bay label
            bay_id = f"CLEAN_{i+1:02d}"
            ax.text(x + 20, y + 15, bay_id,
                   ha='center', va='center', fontsize=8)
            
            # Cleaning icon (water drop)
            ax.plot(x + 20, y + 25, 'bo', markersize=10, alpha=0.3)
        
        # Cleaning area label
        ax.text(500, 140, 'CLEANING & DETAILING\n(4 Bays, Night Shift Only)', 
               ha='center', va='center', fontsize=10, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9))
    
    def _draw_control_room(self, ax):
        """Draw control room and offices"""
        # Control room
        control_room = Rectangle((650, 150), 120, 180,
                               facecolor='#8B4513', alpha=0.6, edgecolor='black')
        ax.add_patch(control_room)
        
        ax.text(710, 240, 'CONTROL\nROOM', 
               ha='center', va='center', fontsize=10, fontweight='bold',
               color='white')
        
        # Operations office
        office = Rectangle((650, 10), 120, 120,
                         facecolor='#D2B48C', alpha=0.7, edgecolor='black')
        ax.add_patch(office)
        
        ax.text(710, 70, 'OPERATIONS\nOFFICE', 
               ha='center', va='center', fontsize=9, fontweight='bold')
    
    def _draw_shunting_yard(self, ax):
        """Draw shunting and maneuvering area"""
        # Shunting yard
        shunting_yard = Rectangle((50, 360), 700, 30,
                                facecolor='#A9A9A9', alpha=0.2, edgecolor='black')
        ax.add_patch(shunting_yard)
        
        ax.text(400, 375, 'SHUNTING YARD', 
               ha='center', va='center', fontsize=9, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9))
        
        # Draw shunting locomotive
        ax.plot(100, 375, 'ks', markersize=12, marker='s')
        ax.text(100, 380, 'SH-01', ha='center', va='bottom', fontsize=7)
    
    def _plot_trains_detailed(self, ax):
        """Plot trains with detailed status indicators"""
        # Map of bay positions (simplified coordinates)
        bay_positions = self._calculate_bay_positions()
        
        train_patches = []
        train_texts = []
        
        for train in self.trains:
            bay_id = train['location']['current_bay']
            
            if bay_id not in bay_positions:
                continue
                
            x, y = bay_positions[bay_id]
            
            # Determine train color based on readiness
            readiness_status = train['readiness_status']
            train_color = self.status_colors.get(readiness_status, 'gray')
            
            # Determine border based on service eligibility
            if train['service_eligible']:
                edgecolor = 'green'
                edgewidth = 2
            elif train['jobcards']['blocks_service']:
                edgecolor = 'red'
                edgewidth = 2
            else:
                edgecolor = 'black'
                edgewidth = 1
            
            # Draw train rectangle
            train_rect = Rectangle((x-4, y-4), 8, 8,
                                 facecolor=train_color,
                                 edgecolor=edgecolor,
                                 linewidth=edgewidth,
                                 alpha=0.8)
            ax.add_patch(train_rect)
            
            # Add train ID
            train_text = ax.text(x, y-8, str(train['train_id']),
                               ha='center', va='top', fontsize=8, fontweight='bold',
                               bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
            train_texts.append(train_text)
            
            # Add small status indicators
            self._add_train_indicators(ax, train, x, y)
            
            train_patches.append(train_rect)
        
        # Create legend for train status
        self._create_train_legend(ax)
    
    def _calculate_bay_positions(self):
        """Calculate approximate positions for each bay type"""
        positions = {}
        
        # A-Series bays (Service area)
        for i in range(20):
            row = i // 10
            col = i % 10
            bay_id = f"A{i+1:02d}"
            x = 60 + col * 16 + 8  # 16m spacing
            y = 160 + row * 29 + 12.5  # 29m spacing
            positions[bay_id] = (x, y)
        
        # IBL bays
        for i in range(5):
            bay_id = f"IBL_{i+1:02d}"
            x = 410 + i * 40 + 15  # 40m spacing
            y = 160 + 15
            positions[bay_id] = (x, y)
        
        # B-Series bays (Standby)
        for i in range(15):
            row = i // 5
            col = i % 5
            bay_id = f"B{i+1:02d}"
            x = 60 + col * 20 + 7.5  # 20m spacing
            y = 20 + row * 25 + 10  # 25m spacing
            positions[bay_id] = (x, y)
        
        # Cleaning bays
        for i in range(4):
            bay_id = f"CLEAN_{i+1:02d}"
            x = 410 + i * 45 + 20
            y = 20 + 15
            positions[bay_id] = (x, y)
        
        return positions
    
    def _add_train_indicators(self, ax, train, x, y):
        """Add small status indicators around train"""
        indicators = []
        
        # Fitness indicator (top right)
        if train['fitness']['all_valid']:
            fitness_color = 'green'
        elif any(issue['status'] == 'expired' for issue in train['fitness']['issues']):
            fitness_color = 'red'
        else:
            fitness_color = 'orange'
        
        fitness_circle = Circle((x+3, y+3), 1.5, facecolor=fitness_color, edgecolor='black', linewidth=0.5)
        ax.add_patch(fitness_circle)
        
        # Job card indicator (top left)
        if train['jobcards']['blocking_count'] > 0:
            job_color = 'red'
        elif train['jobcards']['open_count'] > 0:
            job_color = 'orange'
        else:
            job_color = 'green'
        
        job_triangle = patches.RegularPolygon((x-3, y+3), 3, radius=1.5,
                                            facecolor=job_color, edgecolor='black', linewidth=0.5)
        ax.add_patch(job_triangle)
        
        # Branding indicator (bottom right)
        if train['branding']['has_contract']:
            if train['branding']['urgent']:
                brand_color = 'red'
            else:
                brand_color = 'blue'
            brand_square = Rectangle((x+2, y-5), 3, 3,
                                   facecolor=brand_color, edgecolor='black', linewidth=0.5)
            ax.add_patch(brand_square)
    
    def _create_train_legend(self, ax):
        """Create legend for train status indicators"""
        legend_elements = [
            patches.Patch(facecolor=self.status_colors['excellent'], label='Excellent (90-100)'),
            patches.Patch(facecolor=self.status_colors['good'], label='Good (75-89)'),
            patches.Patch(facecolor=self.status_colors['fair'], label='Fair (60-74)'),
            patches.Patch(facecolor=self.status_colors['limited'], label='Limited (40-59)'),
            patches.Patch(facecolor=self.status_colors['blocked'], label='Blocked (<40)'),
            patches.Patch(facecolor='white', edgecolor='green', linewidth=2, label='Service Eligible'),
            patches.Patch(facecolor='white', edgecolor='red', linewidth=2, label='Blocked by Job'),
        ]
        
        # Add indicator legend
        indicator_text = """
        Train Indicators:
        ● Fitness: Green=Valid, Red=Expired, Orange=Pending
        ▲ Job Cards: Green=None, Orange=Open, Red=Blocking
        ■ Branding: Blue=Contract, Red=Urgent
        """
        
        ax.text(10, 380, indicator_text, fontsize=8,
               bbox=dict(boxstyle="round,pad=0.5", facecolor='white', alpha=0.9))
        
        # Create legend
        ax.legend(handles=legend_elements, loc='upper left', 
                 bbox_to_anchor=(0.02, 0.98), fontsize=8,
                 title='Readiness Status', title_fontsize=9)
    
    def _create_operational_dashboard(self, ax):
        """Create operational status dashboard"""
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis('off')
        
        # Calculate statistics
        total_trains = len(self.trains)
        service_eligible = sum(1 for t in self.trains if t['service_eligible'])
        ibl_trains = sum(1 for t in self.trains if t['status'] == 'in_ibl')
        standby_trains = sum(1 for t in self.trains if t['status'] == 'standby')
        
        # Fitness statistics
        all_valid = sum(1 for t in self.trains if t['fitness']['all_valid'])
        expired_certs = sum(1 for t in self.trains 
                          if any(issue['status'] == 'expired' for issue in t['fitness']['issues']))
        
        # Job card statistics
        blocking_jobs = sum(1 for t in self.trains if t['jobcards']['blocks_service'])
        open_jobs = sum(1 for t in self.trains if t['jobcards']['open_count'] > 0)
        
        # Branding statistics
        branding_trains = sum(1 for t in self.trains if t['branding']['has_contract'])
        urgent_branding = sum(1 for t in self.trains 
                            if t['branding']['has_contract'] and t['branding']['urgent'])
        
        # Section 1: Fleet Summary
        ax.text(1, 9.5, '🚇 FLEET SUMMARY', fontsize=12, fontweight='bold')
        ax.text(1, 8.8, f'Total Trains: {total_trains}', fontsize=10)
        ax.text(1, 8.4, f'Service Ready: {service_eligible}/{total_trains}', fontsize=10)
        ax.text(1, 8.0, f'IBL (Maintenance): {ibl_trains}/5 capacity', fontsize=10)
        ax.text(1, 7.6, f'Standby: {standby_trains}', fontsize=10)
        
        # Service readiness gauge
        readiness_pct = (service_eligible / total_trains) * 100
        self._draw_gauge(ax, 2.5, 7.0, readiness_pct, 'Service Readiness %')
        
        # Section 2: Constraint Analysis
        ax.text(5, 9.5, '⚠️ CONSTRAINT ANALYSIS', fontsize=12, fontweight='bold')
        ax.text(5, 8.8, f'Fitness Issues: {expired_certs} trains with expired certs', fontsize=10)
        ax.text(5, 8.4, f'Blocking Jobs: {blocking_jobs} trains blocked', fontsize=10)
        ax.text(5, 8.0, f'Open Job Cards: {open_jobs} trains need attention', fontsize=10)
        ax.text(5, 7.6, f'Cleaning Needed: {sum(1 for t in self.trains if t["cleaning"]["needs_cleaning"])}', fontsize=10)
        
        # Section 3: Branding Exposure
        ax.text(1, 6.0, '📺 BRANDING EXPOSURE', fontsize=12, fontweight='bold')
        ax.text(1, 5.4, f'Branded Trains: {branding_trains}/{total_trains}', fontsize=10)
        ax.text(1, 5.0, f'Urgent Contracts: {urgent_branding}', fontsize=10)
        
        # Show top 5 urgent brands
        urgent_trains = [t for t in self.trains 
                        if t['branding']['has_contract'] and t['branding']['urgent']]
        urgent_trains.sort(key=lambda x: x['branding']['penalty'], reverse=True)
        
        for i, train in enumerate(urgent_trains[:5]):
            brand = train['branding']
            ax.text(1, 4.4 - i*0.4, 
                   f"Train {train['train_id']}: {brand['brand_name']} - ₹{brand['penalty']:,} penalty",
                   fontsize=8)
        
        # Section 4: Night Planning Status
        ax.text(5, 6.0, '🌙 NIGHT PLANNING STATUS', fontsize=12, fontweight='bold')
        
        current_time = datetime.now()
        planning_window_start = current_time.replace(hour=21, minute=0, second=0)
        planning_window_end = current_time.replace(hour=23, minute=0, second=0)
        
        if planning_window_start <= current_time <= planning_window_end:
            planning_status = "IN PROGRESS"
            status_color = "orange"
        elif current_time < planning_window_start:
            planning_status = "SCHEDULED"
            status_color = "blue"
        else:
            planning_status = "COMPLETED"
            status_color = "green"
        
        ax.text(5, 5.4, f'Planning Window: 21:00 - 23:00', fontsize=10)
        ax.text(5, 5.0, f'Current Status: {planning_status}', fontsize=10, color=status_color)
        
        # Morning peak requirement
        morning_peak_required = 22
        shortage = max(0, morning_peak_required - service_eligible)
        
        if shortage == 0:
            peak_status = "✓ MET"
            peak_color = "green"
        else:
            peak_status = f"⚠ SHORTAGE: {shortage} trains"
            peak_color = "red"
        
        ax.text(5, 4.6, f'Morning Peak Requirement: {morning_peak_required} trains', fontsize=10)
        ax.text(5, 4.2, f'Status: {peak_status}', fontsize=10, color=peak_color, fontweight='bold')
        
        # Section 5: Operational Recommendations
        ax.text(1, 2.5, '💡 OPERATIONAL RECOMMENDATIONS', fontsize=12, fontweight='bold')
        
        recommendations = []
        
        if shortage > 0:
            recommendations.append(f"1. Priority: Renew certificates for {shortage} trains")
        
        if blocking_jobs > 0:
            recommendations.append(f"2. Complete {blocking_jobs} blocking job cards")
        
        if urgent_branding > 0:
            recommendations.append(f"3. Schedule {urgent_branding} branded trains for service")
        
        # Find under-utilized trains
        under_utilized = [t for t in self.trains if t['mileage']['desired_delta'] > 100]
        if under_utilized:
            recommendations.append(f"4. Prioritize {len(under_utilized)} under-utilized trains")
        
        # Default recommendation if no issues
        if not recommendations:
            recommendations.append("All systems nominal. Proceed with standard induction plan.")
        
        for i, rec in enumerate(recommendations[:4]):
            ax.text(1, 2.0 - i*0.35, rec, fontsize=9)
        
        # Section 6: IBL Capacity Status
        ax.text(5, 2.5, '🔧 IBL CAPACITY STATUS', fontsize=12, fontweight='bold')
        
        # Find trains that should go to IBL
        should_be_ibl = [t for t in self.trains 
                        if (not t['fitness']['all_valid'] and not t['service_eligible']) 
                        or t['jobcards']['blocks_service']]
        
        current_ibl = ibl_trains
        ibl_capacity = 5
        ibl_available = ibl_capacity - current_ibl
        
        ax.text(5, 2.0, f'IBL Capacity: {ibl_capacity} slots', fontsize=10)
        ax.text(5, 1.7, f'Currently in IBL: {current_ibl} trains', fontsize=10)
        ax.text(5, 1.4, f'Available Slots: {ibl_available}', fontsize=10)
        ax.text(5, 1.1, f'Recommended for IBL: {len(should_be_ibl)} trains', fontsize=10)
    
    def _draw_gauge(self, ax, x, y, value, label):
        """Draw a simple gauge"""
        # Gauge background
        gauge_bg = patches.Wedge((x, y), 1, 0, 180, width=0.3, facecolor='lightgray', alpha=0.5)
        ax.add_patch(gauge_bg)
        
        # Gauge fill based on value (0-100%)
        angle = (value / 100) * 180
        if value < 70:
            color = 'red'
        elif value < 85:
            color = 'orange'
        else:
            color = 'green'
        
        gauge_fill = patches.Wedge((x, y), 1, 0, angle, width=0.3, facecolor=color, alpha=0.7)
        ax.add_patch(gauge_fill)
        
        # Gauge needle
        needle_angle = np.radians(angle)
        needle_x = x + 0.7 * np.cos(needle_angle)
        needle_y = y + 0.7 * np.sin(needle_angle)
        ax.plot([x, needle_x], [y, needle_y], 'k-', linewidth=2)
        
        # Center dot
        ax.plot(x, y, 'ko', markersize=4)
        
        # Label and value
        ax.text(x, y - 1.5, f'{value:.1f}%', ha='center', va='top', fontsize=9, fontweight='bold')
        ax.text(x, y - 1.8, label, ha='center', va='top', fontsize=8)
    
    def create_train_sample_table(self):
        """Create detailed sample table of train status"""
        print("\n" + "="*80)
        print("KOCHI METRO - TRAIN STATUS SAMPLE (Representative Selection)")
        print("="*80)
        print("\nKey: 🟢=Service Ready  🟡=Standby  🔴=IBL/Maintenance  ⚠️=Constraint\n")
        
        # Group trains by status for better visualization
        status_groups = {
            'Service Ready': [],
            'Standby': [],
            'IBL/Maintenance': [],
            'Blocked': []
        }
        
        for train in self.trains:
            if train['service_eligible'] and train['status'] == 'available':
                status_groups['Service Ready'].append(train)
            elif train['status'] == 'standby':
                status_groups['Standby'].append(train)
            elif train['status'] == 'in_ibl' or train['jobcards']['blocks_service']:
                status_groups['IBL/Maintenance'].append(train)
            elif not train['service_eligible']:
                status_groups['Blocked'].append(train)
        
        # Display sample from each group
        for group_name, trains in status_groups.items():
            if not trains:
                continue
                
            print(f"\n{group_name.upper()} ({len(trains)} trains):")
            print("-" * 80)
            
            # Take up to 5 sample trains from each group
            sample_trains = trains[:5]
            
            for train in sample_trains:
                self._print_train_details(train)
        
        # Print key constraints summary
        print("\n" + "="*80)
        print("KEY CONSTRAINTS SUMMARY")
        print("="*80)
        
        constraints = {
            'Fitness Certificate Expired': sum(1 for t in self.trains 
                                              if any(issue['status'] == 'expired' 
                                                    for issue in t['fitness']['issues'])),
            'Blocking Job Cards': sum(1 for t in self.trains 
                                     if t['jobcards']['blocks_service']),
            'Urgent Branding Contracts': sum(1 for t in self.trains 
                                            if t['branding']['has_contract'] 
                                            and t['branding']['urgent']),
            'Cleaning Overdue': sum(1 for t in self.trains 
                                   if t['cleaning']['needs_cleaning']),
        }
        
        for constraint, count in constraints.items():
            if count > 0:
                print(f"• {constraint}: {count} trains")
    
    def _print_train_details(self, train):
        """Print detailed train information"""
        status_icon = "🟢" if train['service_eligible'] else "🔴" if train['status'] == 'in_ibl' else "🟡"
        
        print(f"\n{status_icon} Train {train['train_id']:02d} | Bay: {train['location']['current_bay']}")
        print(f"  Readiness: {train['readiness_status'].upper()} ({train['readiness_score']})")
        
        # Fitness status
        fitness_status = []
        for dept in ['rolling_stock', 'signalling', 'telecom']:
            status = train['fitness'][dept]
            if status == 'valid':
                fitness_status.append(f"{dept[:3].upper()}:✅")
            elif status == 'expired':
                fitness_status.append(f"{dept[:3].upper()}:❌")
            else:
                fitness_status.append(f"{dept[:3].upper()}:⏳")
        
        print(f"  Fitness: {' '.join(fitness_status)}")
        
        # Job cards
        if train['jobcards']['blocking_count'] > 0:
            print(f"  Job Cards: 🔴 {train['jobcards']['blocking_count']} blocking")
        elif train['jobcards']['open_count'] > 0:
            print(f"  Job Cards: 🟡 {train['jobcards']['open_count']} open")
        else:
            print(f"  Job Cards: 🟢 Clear")
        
        # Branding
        if train['branding']['has_contract']:
            urgency = "⚠️URGENT" if train['branding']['urgent'] else "Active"
            print(f"  Branding: {train['branding']['brand_name']} ({urgency})")
            print(f"    Hours: {train['branding']['current_hours']}/{train['branding']['required_hours']} "
                  f"(Deficit: {train['branding']['deficit']})")
        
        # Mileage
        delta = train['mileage']['desired_delta']
        if delta > 50:
            mileage_status = f"⬆️ Under-used (+{delta} km)"
        elif delta < -50:
            mileage_status = f"⬇️ Over-used ({delta} km)"
        else:
            mileage_status = f"⚖️ Balanced"
        
        print(f"  Mileage: {train['accumulated_km_week']} km this week | {mileage_status}")
        
        # Key constraints
        constraints = []
        if not train['fitness']['all_valid']:
            constraints.append("Fitness certificates")
        if train['jobcards']['blocks_service']:
            constraints.append("Blocking job cards")
        if train['cleaning']['needs_cleaning']:
            constraints.append("Cleaning overdue")
        
        if constraints:
            print(f"  ⚠️ Constraints: {', '.join(constraints)}")


# ========================================
# SCENARIO GENERATOR
# ========================================
class KochiMetroScenarioGenerator:
    """Generate intelligent operational scenarios for Kochi Metro"""
    
    def __init__(self, unified_data):
        self.trains = unified_data
        self.current_time = datetime.now()
    
    def generate_scenario_analysis(self):
        """Generate comprehensive scenario analysis"""
        
        scenario = {
            'timestamp': self.current_time.isoformat(),
            'scenarios': {}
        }
        
        # Scenario 1: Business as Usual
        scenario['scenarios']['business_as_usual'] = self._scenario_business_as_usual()
        
        # Scenario 2: Certificate Renewal Crisis
        scenario['scenarios']['certificate_crisis'] = self._scenario_certificate_crisis()
        
        # Scenario 3: Morning Peak Emergency
        scenario['scenarios']['peak_emergency'] = self._scenario_peak_emergency()
        
        # Scenario 4: Branding Deadline Pressure
        scenario['scenarios']['branding_pressure'] = self._scenario_branding_pressure()
        
        # Scenario 5: IBL Overload
        scenario['scenarios']['ibl_overload'] = self._scenario_ibl_overload()
        
        return scenario
    
    def _scenario_business_as_usual(self):
        """Normal operations scenario"""
        service_eligible = sum(1 for t in self.trains if t['service_eligible'])
        
        return {
            'description': 'Normal operations with sufficient service-ready trains',
            'conditions': [
                f'Service-ready trains: {service_eligible}/40',
                'IBL capacity within limits',
                'No immediate certificate expiries'
            ],
            'recommendations': [
                f'Select {min(22, service_eligible)} trains for morning peak',
                'Use 4-6 trains for standby',
                'Schedule 5 trains for IBL maintenance',
                'Prioritize branded trains based on deadline'
            ],
            'expected_outcome': 'Normal service with 99.5% punctuality',
            'risk_level': 'Low'
        }
    
    def _scenario_certificate_crisis(self):
        """Scenario where multiple certificates expire"""
        expired_trains = [t for t in self.trains 
                         if any(issue['status'] == 'expired' for issue in t['fitness']['issues'])]
        
        return {
            'description': 'Multiple fitness certificates expired, impacting service readiness',
            'conditions': [
                f'{len(expired_trains)} trains with expired certificates',
                'Certificate renewal backlog',
                'Reduced service-ready pool'
            ],
            'recommendations': [
                'IMMEDIATE: Notify Rolling Stock, Signalling, Telecom departments',
                'Create certificate renewal priority list',
                'Use standby trains to fill service gaps',
                'Consider relaxing pending certificates for critical routes',
                'Request emergency certificate renewals'
            ],
            'expected_outcome': 'Potential service reduction if not addressed',
            'risk_level': 'High'
        }
    
    def _scenario_peak_emergency(self):
        """Morning peak service shortage scenario"""
        service_eligible = sum(1 for t in self.trains if t['service_eligible'])
        shortage = max(0, 22 - service_eligible)  # 22 trains needed for peak
        
        return {
            'description': f'Insufficient service-ready trains for morning peak (Shortage: {shortage})',
            'conditions': [
                f'Service-ready trains: {service_eligible}/40',
                f'Morning peak requirement: 22 trains',
                f'Shortage: {shortage} trains'
            ],
            'recommendations': [
                'ACTIVATE CONTINGENCY PLAN',
                '1. Prioritize trains with pending certificates',
                '2. Complete quick-turn job cards (<2 hours)',
                '3. Bring standby trains into service',
                '4. Request departmental overtime for certificate renewals',
                '5. Consider 15-minute frequency reduction if shortage > 3'
            ],
            'expected_outcome': 'Possible frequency reduction or shorter trains',
            'risk_level': 'Critical'
        }
    
    def _scenario_branding_pressure(self):
        """Scenario with multiple urgent branding contracts"""
        urgent_branding = [t for t in self.trains 
                          if t['branding']['has_contract'] and t['branding']['urgent']]
        
        total_penalty = sum(t['branding']['penalty'] for t in urgent_branding)
        
        return {
            'description': f'Multiple urgent branding contracts with potential penalty: ₹{total_penalty:,}',
            'conditions': [
                f'{len(urgent_branding)} urgent branding contracts',
                f'Total potential penalty: ₹{total_penalty:,}',
                'High exposure deficit across multiple brands'
            ],
            'recommendations': [
                'Prioritize branded trains for service',
                'Create branding exposure schedule',
                'Extend operating hours for branded trains if needed',
                'Communicate with brand managers',
                'Document all exposure hours meticulously'
            ],
            'expected_outcome': 'Potential revenue protection or penalty mitigation',
            'risk_level': 'Medium-High'
        }
    
    def _scenario_ibl_overload(self):
        """IBL capacity exceeded scenario"""
        ibl_trains = sum(1 for t in self.trains if t['status'] == 'in_ibl')
        should_be_ibl = [t for t in self.trains 
                        if (not t['fitness']['all_valid'] and not t['service_eligible']) 
                        or t['jobcards']['blocks_service']]
        
        return {
            'description': f'IBL capacity overload with {len(should_be_ibl)} trains needing maintenance',
            'conditions': [
                f'Current IBL occupancy: {ibl_trains}/5',
                f'Trains needing IBL: {len(should_be_ibl)}',
                'Maintenance backlog building'
            ],
            'recommendations': [
                'Implement triage system for IBL admissions',
                'Prioritize safety-critical repairs',
                'Use external maintenance facilities if available',
                'Extend maintenance shifts',
                'Postpone non-critical maintenance'
            ],
            'expected_outcome': 'Extended maintenance timelines',
            'risk_level': 'Medium'
        }
    
    def print_scenario_report(self):
        """Print comprehensive scenario report"""
        print("\n" + "="*100)
        print("KOCHI METRO OPERATIONAL SCENARIO ANALYSIS")
        print(f"Generated: {self.current_time.strftime('%Y-%m-%d %H:%M IST')}")
        print("="*100)
        
        scenarios = self.generate_scenario_analysis()
        
        for scenario_name, details in scenarios['scenarios'].items():
            print(f"\n📋 SCENARIO: {scenario_name.upper().replace('_', ' ')}")
            print("-" * 80)
            print(f"Description: {details['description']}")
            print(f"Risk Level: {details['risk_level']}")
            
            print("\nConditions:")
            for condition in details['conditions']:
                print(f"  • {condition}")
            
            print("\nRecommended Actions:")
            for i, action in enumerate(details['recommendations'], 1):
                print(f"  {i}. {action}")
            
            print(f"\nExpected Outcome: {details['expected_outcome']}")
            print("-" * 80)


# ========================================
# MAIN EXECUTION
# ========================================
def visualize_kochi_metro_scenario():
    """Main function to visualize Kochi Metro scenario"""
    
    # Load unified data (from your generated JSON)
    try:
        with open('kmrl_datasets/unified_train_models.json', 'r') as f:
            unified_data = json.load(f)
        
        print("🚇 Loading Kochi Metro Operational Data...")
        print(f"Total Trains: {len(unified_data)}")
        
        # Calculate key statistics
        service_eligible = sum(1 for t in unified_data if t['service_eligible'])
        ibl_trains = sum(1 for t in unified_data if t['status'] == 'in_ibl')
        urgent_branding = sum(1 for t in unified_data 
                             if t['branding']['has_contract'] and t['branding']['urgent'])
        
        print(f"✅ Service Ready: {service_eligible} trains")
        print(f"🔧 In IBL: {ibl_trains} trains")
        print(f"📺 Urgent Branding: {urgent_branding} contracts")
        print(f"🎯 Morning Peak Requirement: 22 trains")
        
        if service_eligible >= 22:
            print("🎉 STATUS: SUFFICIENT TRAINS FOR MORNING PEAK")
        else:
            print(f"⚠️ ALERT: SHORTAGE OF {22 - service_eligible} TRAINS FOR MORNING PEAK")
        
        print("\n" + "="*80)
        
        # Create visualizer
        visualizer = KochiMetroVisualizer(unified_data)
        
        # Generate visualization
        print("Creating depot layout visualization...")
        fig = visualizer.create_depot_layout()
        
        # Save visualization
        fig.savefig('kochi_metro_depot_layout.png', dpi=150, bbox_inches='tight')
        print("✅ Visualization saved as 'kochi_metro_depot_layout.png'")
        
        # Generate train sample table
        print("\n" + "="*80)
        visualizer.create_train_sample_table()
        
        # Generate scenario analysis
        print("\n" + "="*80)
        print("\n🔍 GENERATING OPERATIONAL SCENARIOS...")
        print("="*80)
        
        scenario_generator = KochiMetroScenarioGenerator(unified_data)
        scenario_generator.print_scenario_report()
        
        # Save scenario analysis to JSON
        scenarios = scenario_generator.generate_scenario_analysis()
        with open('kochi_metro_scenarios.json', 'w') as f:
            json.dump(scenarios, f, indent=2)
        
        print("\n" + "="*80)
        print("📊 SUMMARY OF FILES GENERATED:")
        print("="*80)
        print("1. kochi_metro_depot_layout.png - Visual depot layout with train positions")
        print("2. Console output - Detailed train status and scenarios")
        print("3. kochi_metro_scenarios.json - Complete scenario analysis (JSON)")
        print("\n🎯 NEXT STEPS FOR NIGHT PLANNING:")
        print("1. Review service eligibility list")
        print("2. Address critical constraints (expired certificates, blocking jobs)")
        print("3. Create induction plan for morning peak")
        print("4. Schedule IBL maintenance for non-serviceable trains")
        print("5. Optimize for branding exposure where possible")
        
        plt.show()
        
    except FileNotFoundError:
        print("❌ ERROR: Could not find unified_train_models.json")
        print("Please run the data generation script first:")
        print("  python generate_kmrl_data.py")
    except Exception as e:
        print(f"❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    visualize_kochi_metro_scenario()