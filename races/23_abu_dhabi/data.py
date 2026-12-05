"""
Abu Dhabi Grand Prix (Yas Marina Circuit), round 23, season finale
Qualifying from the official F1 classification (the timing API had not
published round 23 yet). Dry qualifying.
Grid is the official starting grid, identical to qualifying order (no penalties).
Bortoleto set no Q2 time (DNF), so his Q1 lap is used.
q_time is each driver's fastest lap across Q1 to Q3.
FP1_TIMES holds each driver's best lap across FP1 to FP3 (all dry). FP1
reserves (Iwasa, Vesti, Vandoorne, Crawford) are left out.
"""

RACE_INFO = {'name': 'Abu Dhabi Grand Prix', 'circuit': 'Yas Marina Circuit', 'date': '2026-12-06', 'round': 23, 'is_sprint_weekend': False}

GRID = [
    {'driver': 'Isack Hadjar', 'team': 'Red Bull', 'pos': 1, 'q_time': 83.956},
    {'driver': 'Andrea Kimi Antonelli', 'team': 'Mercedes', 'pos': 2, 'q_time': 84.07300000000001},
    {'driver': 'George Russell', 'team': 'Mercedes', 'pos': 3, 'q_time': 84.16},
    {'driver': 'Max Verstappen', 'team': 'Red Bull', 'pos': 4, 'q_time': 84.164},
    {'driver': 'Oscar Piastri', 'team': 'McLaren', 'pos': 5, 'q_time': 84.22200000000001},
    {'driver': 'Lewis Hamilton', 'team': 'Ferrari', 'pos': 6, 'q_time': 84.225},
    {'driver': 'Lando Norris', 'team': 'McLaren', 'pos': 7, 'q_time': 84.309},
    {'driver': 'Charles Leclerc', 'team': 'Ferrari', 'pos': 8, 'q_time': 84.39},
    {'driver': 'Arvid Lindblad', 'team': 'Racing Bulls', 'pos': 9, 'q_time': 84.713},
    {'driver': 'Liam Lawson', 'team': 'Racing Bulls', 'pos': 10, 'q_time': 85.053},
    {'driver': 'Pierre Gasly', 'team': 'Alpine', 'pos': 11, 'q_time': 85.169},
    {'driver': 'Nico Hulkenberg', 'team': 'Audi', 'pos': 12, 'q_time': 85.21000000000001},
    {'driver': 'Franco Colapinto', 'team': 'Alpine', 'pos': 13, 'q_time': 85.32},
    {'driver': 'Ollie Bearman', 'team': 'Haas', 'pos': 14, 'q_time': 85.548},
    {'driver': 'Carlos Sainz', 'team': 'Williams', 'pos': 15, 'q_time': 85.801},
    {'driver': 'Gabriel Bortoleto', 'team': 'Audi', 'pos': 16, 'q_time': 85.476},
    {'driver': 'Alex Albon', 'team': 'Williams', 'pos': 17, 'q_time': 86.102},
    {'driver': 'Rafael Camara', 'team': 'Haas', 'pos': 18, 'q_time': 86.458},
    {'driver': 'Fernando Alonso', 'team': 'Aston Martin', 'pos': 19, 'q_time': 86.513},
    {'driver': 'Lance Stroll', 'team': 'Aston Martin', 'pos': 20, 'q_time': 86.81},
    {'driver': 'Valtteri Bottas', 'team': 'Cadillac', 'pos': 21, 'q_time': 86.851},
    {'driver': 'Sergio Perez', 'team': 'Cadillac', 'pos': 22, 'q_time': 86.994},
]

FP1_TIMES = {
    'Lando Norris': 84.902,
    'George Russell': 85.062,
    'Oscar Piastri': 85.104,
    'Max Verstappen': 85.155,
    'Andrea Kimi Antonelli': 85.296,
    'Isack Hadjar': 85.344,
    'Lewis Hamilton': 85.365,
    'Charles Leclerc': 85.472,
    'Arvid Lindblad': 85.631,
    'Gabriel Bortoleto': 85.746,
    'Liam Lawson': 85.967,
    'Nico Hulkenberg': 85.972,
    'Pierre Gasly': 86.254,
    'Franco Colapinto': 86.394,
    'Ollie Bearman': 86.462,
    'Alex Albon': 86.719,
    'Carlos Sainz': 86.861,
    'Rafael Camara': 86.907,
    'Fernando Alonso': 87.084,
    'Lance Stroll': 87.359,
    'Valtteri Bottas': 87.461,
    'Sergio Perez': 87.524,
}

SPRINT_RESULT = []

DRIVER_EXPERIENCE = {
    'Isack Hadjar': {'f1_seasons': 2, 'r1_finish': 8},
    'Andrea Kimi Antonelli': {'f1_seasons': 2, 'r1_finish': 1},
    'George Russell': {'f1_seasons': 7, 'r1_finish': 2},
    'Max Verstappen': {'f1_seasons': 11, 'r1_finish': 4},
    'Oscar Piastri': {'f1_seasons': 4, 'r1_finish': 3},
    'Lewis Hamilton': {'f1_seasons': 19, 'r1_finish': 6},
    'Lando Norris': {'f1_seasons': 7, 'r1_finish': 5},
    'Charles Leclerc': {'f1_seasons': 8, 'r1_finish': 7},
    'Arvid Lindblad': {'f1_seasons': 0, 'r1_finish': 22},
    'Liam Lawson': {'f1_seasons': 2, 'r1_finish': 9},
    'Pierre Gasly': {'f1_seasons': 9, 'r1_finish': 14},
    'Nico Hulkenberg': {'f1_seasons': 14, 'r1_finish': 12},
    'Franco Colapinto': {'f1_seasons': 2, 'r1_finish': 13},
    'Ollie Bearman': {'f1_seasons': 2, 'r1_finish': 11},
    'Carlos Sainz': {'f1_seasons': 11, 'r1_finish': 15},
    'Gabriel Bortoleto': {'f1_seasons': 2, 'r1_finish': 10},
    'Alex Albon': {'f1_seasons': 6, 'r1_finish': 17},
    'Rafael Camara': {'f1_seasons': 0, 'r1_finish': 16},
    'Fernando Alonso': {'f1_seasons': 23, 'r1_finish': 20},
    'Lance Stroll': {'f1_seasons': 9, 'r1_finish': 21},
    'Valtteri Bottas': {'f1_seasons': 13, 'r1_finish': 19},
    'Sergio Perez': {'f1_seasons': 15, 'r1_finish': 18},
}

TEAM_PACE_DEFICIT = {
    'Red Bull': 0.0,
    'Mercedes': 0.117,
    'McLaren': 0.266,
    'Ferrari': 0.269,
    'Racing Bulls': 0.757,
    'Alpine': 1.213,
    'Audi': 1.254,
    'Haas': 1.592,
    'Williams': 1.845,
    'Aston Martin': 2.557,
    'Cadillac': 2.895,
}

# Per-team launch quality.  # carried over from previous data.py
START_PROCEDURE = {'Mercedes': 0.0, 'Ferrari': 0.05, 'McLaren': 0.05, 'Red Bull': 0.0, 'Alpine': 0.0, 'Racing Bulls': 0.0, 'Audi': -0.02, 'Haas': 0.02, 'Williams': -0.02, 'Aston Martin': -0.05, 'Cadillac': -0.08}

# Per-team 2026 hybrid deployment estimates.  # carried over from previous data.py
ENERGY_READINESS = {'Mercedes': 0.88, 'McLaren': 0.85, 'Ferrari': 0.8, 'Red Bull': 0.78, 'Racing Bulls': 0.7, 'Alpine': 0.6, 'Williams': 0.62, 'Haas': 0.58, 'Audi': 0.5, 'Aston Martin': 0.45, 'Cadillac': 0.4}

# type is 'high_speed' / 'street' / 'balanced'.  # carried over from previous data.py
CIRCUIT = {'type': 'balanced', 'pit_loss_seconds': 21}

# hardness: 0=softest, 1=hardest.  # carried over from previous data.py
TYRE_COMPOUNDS = {'hardness': 0.5, 'one_stop_probability': 0.65}

# Forecast (formula1.com, Khaleej Times): race day dry, 0% rain. Track about 43C at the
# 5pm start, cooling after dark. 36 is an estimated race average (30 vs 43 moves Hadjar 37.1% to 35.5%).
WEATHER = {'track_temp_c': 36, 'rain_probability': 0.0}

# Past results at this circuit, per driver.  # carried over from previous data.py
CIRCUIT_HISTORY = {}
