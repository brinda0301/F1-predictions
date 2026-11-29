"""
Qatar Grand Prix (Lusail International Circuit), round 22
Qualifying and grid from the official F1 classification (the timing API had the
order but no lap times). Dry qualifying.
Grid is the official starting grid: Camara 3 places for impeding (P15 to P18),
Perez 5 places for a collision at R21 (already last).
q_time is each driver's fastest lap across Q1 to Q3, the standard rule for a
dry session.
FP1_TIMES holds each driver's best lap across FP1 to FP3 (all dry), from the
official F1 classification. Crawford (reserve, FP1) is left out.
"""

RACE_INFO = {'name': 'Qatar Grand Prix', 'circuit': 'Lusail International Circuit', 'date': '2026-11-29', 'round': 22, 'is_sprint_weekend': False}

GRID = [
    {'driver': 'George Russell', 'team': 'Mercedes', 'pos': 1, 'q_time': 81.695},
    {'driver': 'Andrea Kimi Antonelli', 'team': 'Mercedes', 'pos': 2, 'q_time': 81.82300000000001},
    {'driver': 'Lando Norris', 'team': 'McLaren', 'pos': 3, 'q_time': 82.175},
    {'driver': 'Oscar Piastri', 'team': 'McLaren', 'pos': 4, 'q_time': 82.245},
    {'driver': 'Isack Hadjar', 'team': 'Red Bull', 'pos': 5, 'q_time': 82.291},
    {'driver': 'Max Verstappen', 'team': 'Red Bull', 'pos': 6, 'q_time': 82.332},
    {'driver': 'Charles Leclerc', 'team': 'Ferrari', 'pos': 7, 'q_time': 82.955},
    {'driver': 'Arvid Lindblad', 'team': 'Racing Bulls', 'pos': 8, 'q_time': 83.032},
    {'driver': 'Lewis Hamilton', 'team': 'Ferrari', 'pos': 9, 'q_time': 83.108},
    {'driver': 'Liam Lawson', 'team': 'Racing Bulls', 'pos': 10, 'q_time': 83.127},
    {'driver': 'Ollie Bearman', 'team': 'Haas', 'pos': 11, 'q_time': 83.367},
    {'driver': 'Pierre Gasly', 'team': 'Alpine', 'pos': 12, 'q_time': 83.568},
    {'driver': 'Gabriel Bortoleto', 'team': 'Audi', 'pos': 13, 'q_time': 83.654},
    {'driver': 'Franco Colapinto', 'team': 'Alpine', 'pos': 14, 'q_time': 83.65899999999999},
    {'driver': 'Nico Hulkenberg', 'team': 'Audi', 'pos': 15, 'q_time': 83.867},
    {'driver': 'Carlos Sainz', 'team': 'Williams', 'pos': 16, 'q_time': 84.37},
    {'driver': 'Alex Albon', 'team': 'Williams', 'pos': 17, 'q_time': 84.55199999999999},
    {'driver': 'Rafael Camara', 'team': 'Haas', 'pos': 18, 'q_time': 83.863},
    {'driver': 'Fernando Alonso', 'team': 'Aston Martin', 'pos': 19, 'q_time': 84.71000000000001},
    {'driver': 'Lance Stroll', 'team': 'Aston Martin', 'pos': 20, 'q_time': 85.25},
    {'driver': 'Valtteri Bottas', 'team': 'Cadillac', 'pos': 21, 'q_time': 85.363},
    {'driver': 'Sergio Perez', 'team': 'Cadillac', 'pos': 22, 'q_time': 85.799},
]

FP1_TIMES = {
    'Andrea Kimi Antonelli': 82.4,
    'George Russell': 82.649,
    'Max Verstappen': 82.91,
    'Isack Hadjar': 83.087,
    'Charles Leclerc': 83.208,
    'Lando Norris': 83.268,
    'Oscar Piastri': 83.289,
    'Arvid Lindblad': 83.651,
    'Lewis Hamilton': 83.776,
    'Liam Lawson': 84.059,
    'Nico Hulkenberg': 84.197,
    'Gabriel Bortoleto': 84.231,
    'Ollie Bearman': 84.343,
    'Pierre Gasly': 84.381,
    'Rafael Camara': 84.63,
    'Franco Colapinto': 84.638,
    'Fernando Alonso': 85.096,
    'Carlos Sainz': 85.177,
    'Alex Albon': 85.276,
    'Lance Stroll': 85.765,
    'Valtteri Bottas': 86.257,
    'Sergio Perez': 86.686,
}

SPRINT_RESULT = []

DRIVER_EXPERIENCE = {
    'George Russell': {'f1_seasons': 7, 'r1_finish': 9},
    'Andrea Kimi Antonelli': {'f1_seasons': 2, 'r1_finish': 4},
    'Lando Norris': {'f1_seasons': 7, 'r1_finish': 2},
    'Oscar Piastri': {'f1_seasons': 4, 'r1_finish': 3},
    'Isack Hadjar': {'f1_seasons': 2, 'r1_finish': 15},
    'Max Verstappen': {'f1_seasons': 11, 'r1_finish': 1},
    'Charles Leclerc': {'f1_seasons': 8, 'r1_finish': 10},
    'Arvid Lindblad': {'f1_seasons': 0, 'r1_finish': 20},
    'Lewis Hamilton': {'f1_seasons': 19, 'r1_finish': 7},
    'Liam Lawson': {'f1_seasons': 2, 'r1_finish': 14},
    'Ollie Bearman': {'f1_seasons': 2, 'r1_finish': 13},
    'Pierre Gasly': {'f1_seasons': 9, 'r1_finish': 5},
    'Gabriel Bortoleto': {'f1_seasons': 2, 'r1_finish': 12},
    'Franco Colapinto': {'f1_seasons': 2, 'r1_finish': 6},
    'Nico Hulkenberg': {'f1_seasons': 14, 'r1_finish': 11},
    'Carlos Sainz': {'f1_seasons': 11, 'r1_finish': 8},
    'Alex Albon': {'f1_seasons': 6, 'r1_finish': 22},
    'Rafael Camara': {'f1_seasons': 0, 'r1_finish': 16},
    'Fernando Alonso': {'f1_seasons': 23, 'r1_finish': 19},
    'Lance Stroll': {'f1_seasons': 9, 'r1_finish': 17},
    'Valtteri Bottas': {'f1_seasons': 13, 'r1_finish': 18},
    'Sergio Perez': {'f1_seasons': 15, 'r1_finish': 21},
}

TEAM_PACE_DEFICIT = {
    'Mercedes': 0.0,
    'McLaren': 0.48,
    'Red Bull': 0.596,
    'Ferrari': 1.26,
    'Racing Bulls': 1.337,
    'Haas': 1.672,
    'Alpine': 1.873,
    'Audi': 1.959,
    'Williams': 2.675,
    'Aston Martin': 3.015,
    'Cadillac': 3.668,
}

# Per-team launch quality.
START_PROCEDURE = {'Mercedes': 0.0, 'Ferrari': 0.05, 'McLaren': 0.05, 'Red Bull': 0.0, 'Alpine': 0.0, 'Racing Bulls': 0.0, 'Audi': -0.02, 'Haas': 0.02, 'Williams': -0.02, 'Aston Martin': -0.05, 'Cadillac': -0.08}

# Per-team 2026 hybrid deployment estimates.
ENERGY_READINESS = {'Mercedes': 0.88, 'McLaren': 0.85, 'Ferrari': 0.8, 'Red Bull': 0.78, 'Racing Bulls': 0.7, 'Alpine': 0.6, 'Williams': 0.62, 'Haas': 0.58, 'Audi': 0.5, 'Aston Martin': 0.45, 'Cadillac': 0.4}

# type is 'high_speed' / 'street' / 'balanced'.
CIRCUIT = {'type': 'balanced', 'pit_loss_seconds': 21}

# hardness: 0=softest, 1=hardest.
TYRE_COMPOUNDS = {'hardness': 0.5, 'one_stop_probability': 0.65}

# Lusail night race. No 2026 race-day forecast found. Every Qatar GP since 2021 ran dry.
WEATHER = {'track_temp_c': 27, 'rain_probability': 0.0}

# Past results at this circuit, per driver.
CIRCUIT_HISTORY = {}
