"""
Las Vegas Grand Prix (Las Vegas Strip Circuit), round 21
Qualifying and grid from the official F1 classification (the timing API had not
published round 21 yet). Dry qualifying.
Grid is the official post-penalty starting grid: Antonelli 5 places (pole lap
1:33.893, starts P6), Piastri 10, Sainz 10, Stroll 10, Bearman 35 (no time
inside 107%, permitted to start).
q_time is each driver's fastest lap across Q1 to Q3, the standard rule for a
dry session.
FP1_TIMES holds FP3 only. FP2 ran about 13s slower (wet track) and FP1 was not
supplied, so both are left out.
"""

RACE_INFO = {'name': 'Las Vegas Grand Prix', 'circuit': 'Las Vegas Strip Circuit', 'date': '2026-11-22', 'round': 21, 'is_sprint_weekend': False}

GRID = [
    {'driver': 'Max Verstappen', 'team': 'Red Bull', 'pos': 1, 'q_time': 94.15100000000001},
    {'driver': 'George Russell', 'team': 'Mercedes', 'pos': 2, 'q_time': 94.22399999999999},
    {'driver': 'Lando Norris', 'team': 'McLaren', 'pos': 3, 'q_time': 94.244},
    {'driver': 'Isack Hadjar', 'team': 'Red Bull', 'pos': 4, 'q_time': 94.592},
    {'driver': 'Arvid Lindblad', 'team': 'Racing Bulls', 'pos': 5, 'q_time': 94.668},
    {'driver': 'Andrea Kimi Antonelli', 'team': 'Mercedes', 'pos': 6, 'q_time': 93.893},
    {'driver': 'Liam Lawson', 'team': 'Racing Bulls', 'pos': 7, 'q_time': 95.048},
    {'driver': 'Pierre Gasly', 'team': 'Alpine', 'pos': 8, 'q_time': 94.559},
    {'driver': 'Franco Colapinto', 'team': 'Alpine', 'pos': 9, 'q_time': 94.982},
    {'driver': 'Charles Leclerc', 'team': 'Ferrari', 'pos': 10, 'q_time': 95.03999999999999},
    {'driver': 'Lewis Hamilton', 'team': 'Ferrari', 'pos': 11, 'q_time': 95.253},
    {'driver': 'Nico Hulkenberg', 'team': 'Audi', 'pos': 12, 'q_time': 95.46000000000001},
    {'driver': 'Gabriel Bortoleto', 'team': 'Audi', 'pos': 13, 'q_time': 95.993},
    {'driver': 'Alex Albon', 'team': 'Williams', 'pos': 14, 'q_time': 95.856},
    {'driver': 'Rafael Camara', 'team': 'Haas', 'pos': 15, 'q_time': 96.22},
    {'driver': 'Sergio Perez', 'team': 'Cadillac', 'pos': 16, 'q_time': 97.38300000000001},
    {'driver': 'Oscar Piastri', 'team': 'McLaren', 'pos': 17, 'q_time': 94.763},
    {'driver': 'Fernando Alonso', 'team': 'Aston Martin', 'pos': 18, 'q_time': 97.4},
    {'driver': 'Valtteri Bottas', 'team': 'Cadillac', 'pos': 19, 'q_time': 97.601},
    {'driver': 'Carlos Sainz', 'team': 'Williams', 'pos': 20, 'q_time': 95.588},
    {'driver': 'Lance Stroll', 'team': 'Aston Martin', 'pos': 21, 'q_time': 97.55},
    {'driver': 'Ollie Bearman', 'team': 'Haas', 'pos': 22, 'q_time': 108.005},
]

FP1_TIMES = {
    'George Russell': 94.041,
    'Andrea Kimi Antonelli': 94.952,
    'Lando Norris': 95.015,
    'Charles Leclerc': 95.191,
    'Franco Colapinto': 95.198,
    'Max Verstappen': 95.35,
    'Liam Lawson': 95.402,
    'Lewis Hamilton': 95.434,
    'Pierre Gasly': 95.443,
    'Arvid Lindblad': 95.45,
    'Isack Hadjar': 95.493,
    'Oscar Piastri': 95.804,
    'Carlos Sainz': 95.986,
    'Nico Hulkenberg': 96.391,
    'Alex Albon': 96.446,
    'Gabriel Bortoleto': 96.747,
    'Ollie Bearman': 96.938,
    'Rafael Camara': 97.012,
    'Sergio Perez': 97.132,
    'Fernando Alonso': 97.249,
    'Lance Stroll': 97.681,
    'Valtteri Bottas': 97.696,
}

SPRINT_RESULT = []

DRIVER_EXPERIENCE = {
    'Max Verstappen': {'f1_seasons': 11, 'r1_finish': 2},
    'George Russell': {'f1_seasons': 7, 'r1_finish': 4},
    'Lando Norris': {'f1_seasons': 7, 'r1_finish': 1},
    'Isack Hadjar': {'f1_seasons': 2, 'r1_finish': 3},
    'Arvid Lindblad': {'f1_seasons': 0, 'r1_finish': 11},
    'Andrea Kimi Antonelli': {'f1_seasons': 2, 'r1_finish': 5},
    'Liam Lawson': {'f1_seasons': 2, 'r1_finish': 7},
    'Pierre Gasly': {'f1_seasons': 9, 'r1_finish': 14},
    'Franco Colapinto': {'f1_seasons': 2, 'r1_finish': 13},
    'Charles Leclerc': {'f1_seasons': 8, 'r1_finish': 8},
    'Lewis Hamilton': {'f1_seasons': 19, 'r1_finish': 9},
    'Nico Hulkenberg': {'f1_seasons': 14, 'r1_finish': 10},
    'Gabriel Bortoleto': {'f1_seasons': 2, 'r1_finish': 16},
    'Alex Albon': {'f1_seasons': 6, 'r1_finish': 15},
    'Rafael Camara': {'f1_seasons': 0, 'r1_finish': 20},
    'Sergio Perez': {'f1_seasons': 15, 'r1_finish': 18},
    'Oscar Piastri': {'f1_seasons': 4, 'r1_finish': 6},
    'Fernando Alonso': {'f1_seasons': 23, 'r1_finish': 12},
    'Valtteri Bottas': {'f1_seasons': 13, 'r1_finish': 22},
    'Carlos Sainz': {'f1_seasons': 11, 'r1_finish': 19},
    'Lance Stroll': {'f1_seasons': 9, 'r1_finish': 21},
    'Ollie Bearman': {'f1_seasons': 2, 'r1_finish': 17},
}

TEAM_PACE_DEFICIT = {
    'Mercedes': 0.0,
    'Red Bull': 0.258,
    'McLaren': 0.351,
    'Alpine': 0.666,
    'Racing Bulls': 0.775,
    'Ferrari': 1.147,
    'Audi': 1.567,
    'Williams': 1.695,
    'Haas': 2.327,
    'Cadillac': 3.49,
    'Aston Martin': 3.507,
}

# Per-team launch quality.
START_PROCEDURE = {'Mercedes': 0.0, 'Ferrari': 0.05, 'McLaren': 0.05, 'Red Bull': 0.0, 'Alpine': 0.0, 'Racing Bulls': 0.0, 'Audi': -0.02, 'Haas': 0.02, 'Williams': -0.02, 'Aston Martin': -0.05, 'Cadillac': -0.08}

# Per-team 2026 hybrid deployment estimates.
ENERGY_READINESS = {'Mercedes': 0.88, 'McLaren': 0.85, 'Ferrari': 0.8, 'Red Bull': 0.78, 'Racing Bulls': 0.7, 'Alpine': 0.6, 'Williams': 0.62, 'Haas': 0.58, 'Audi': 0.5, 'Aston Martin': 0.45, 'Cadillac': 0.4}

# type is 'high_speed' / 'street' / 'balanced'.
CIRCUIT = {'type': 'balanced', 'pit_loss_seconds': 21}

# hardness: 0=softest, 1=hardest.
TYRE_COMPOUNDS = {'hardness': 0.5, 'one_stop_probability': 0.65}

# Race forecast (formula1.com): dry, 0% rain, air 5 to 11C at night.
WEATHER = {'track_temp_c': 12, 'rain_probability': 0.0}

# Past results at this circuit, per driver.
CIRCUIT_HISTORY = {}
