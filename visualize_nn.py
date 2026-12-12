import pygame
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

# 1. Load your saved champion model, scaler, and dataset
model = tf.keras.models.load_model('Output/house_price_model_optimised.keras')
scaler = joblib.load('Output/scaler_optimised.pkl')

df = pd.read_csv('Training-data/housing.csv')
df['house_age'] = 2026 - df['Built Year']
df['was_renovated'] = (df['Renovation Year'] > 0).astype(int)

wanted_features = [
    'number of bedrooms', 'number of bathrooms', 'living area', 'lot area',
    'number of floors', 'waterfront present', 'number of views',
    'condition of the house', 'grade of the house',
    'Area of the house(excluding basement)', 'Area of the basement',
    'house_age', 'was_renovated', 'Lattitude', 'Longitude',
    'living_area_renov', 'lot_area_renov', 'Number of schools nearby',
    'Distance from the airport'
]

X_scaled = scaler.transform(df[wanted_features])
y_actual = df['Price'].values

# 2. Extract Dense layer weights and internal activations cleanly
dense_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)]
weights = [layer.get_weights()[0] for layer in dense_layers]
layer_outputs = [layer.output for layer in dense_layers]
activation_model = tf.keras.Model(inputs=model.inputs, outputs=layer_outputs)

# Pre-calculate activations for 500 houses so 60 FPS playback stays smooth
NUM_SAMPLES = 500
batch_samples = X_scaled[:NUM_SAMPLES]
batch_raw_acts = activation_model.predict(batch_samples, verbose=0)

# 3. Pygame Display Setup (Auto-fits comfortably to your screen without clipping)
pygame.init()
screen_info = pygame.display.Info()
WIDTH = min(1360, int(screen_info.current_w * 0.88))
HEIGHT = min(820, int(screen_info.current_h * 0.84))

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Full Neural Network Visualizer (19 -> 128 -> 64 -> 32 -> 1)")
font = pygame.font.SysFont("consolas", 17, bold=True)
small_font = pygame.font.SysFont("consolas", 12)
label_font = pygame.font.SysFont("consolas", 11)

# Exact layer sizes: [19, 128, 64, 32, 1]
layer_sizes = [X_scaled.shape[1]] + [w.shape[1] for w in weights]
layer_names = ["Inputs (19)", "Dense (128)", "Dense (64)", "Dense (32)", "Price (1)"]

# Calculate (x, y) coordinates with tight margins so the bottom row never clips
node_positions = []
left_margin = 220
right_margin = 80
x_spacing = (WIDTH - left_margin - right_margin) // (len(layer_sizes) - 1)

top_margin = 80
bottom_margin = 55
usable_height = HEIGHT - top_margin - bottom_margin

for layer_idx, count in enumerate(layer_sizes):
    x = left_margin + layer_idx * x_spacing
    if count == 1:
        layer_coords = [(x, top_margin + usable_height // 2)]
    else:
        y_spacing = usable_height / (count - 1)
        layer_coords = [(x, int(top_margin + i * y_spacing)) for i in range(count)]
    node_positions.append(layer_coords)

# Create a transparent overlay surface so lines blend smoothly without lagging
line_surface = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)

# Pre-filter the strongest connections so 60 FPS stays ultra-fast
filtered_edges = []
for l_idx, w_matrix in enumerate(weights):
    abs_w = np.abs(w_matrix)
    threshold = np.percentile(abs_w, 72)
    scale_w = np.percentile(abs_w, 95) + 1e-5
    src_i, dst_j = np.where(abs_w >= threshold)
    
    edges = []
    for i, j in zip(src_i, dst_j):
        w_val = w_matrix[i, j]
        norm_w = min(abs(w_val) / scale_w, 1.0)
        edges.append((i, j, w_val >= 0, norm_w))
    filtered_edges.append(edges)

# 4. Main Animation Loop
clock = pygame.time.Clock()
house_idx = 0
display_idx = 0
frame_counter = 0
paused = False
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            paused = not paused

    # Switch to a new house every 2 frames (30 houses per second at 60 FPS) when not paused
    if not paused and frame_counter % 2 == 0:
        display_idx = house_idx
        all_activations = [batch_samples[display_idx]] + [act[display_idx] for act in batch_raw_acts]
        predicted_price = batch_raw_acts[-1][display_idx][0]
        actual_price = y_actual[display_idx]
        house_idx = (house_idx + 1) % NUM_SAMPLES
    frame_counter += 1

    screen.fill((14, 22, 19))
    line_surface.fill((0, 0, 0, 0))

    # Draw Header & Live Readout
    status_text = " [PAUSED - Press SPACE]" if paused else " [Press SPACE to Pause]"
    title_surf = font.render(
        f"EXACT NEURAL NETWORK (19 -> 128 -> 64 -> 32 -> 1){status_text}",
        True, (120, 230, 180)
    )
    info_surf = small_font.render(
        f"House #{display_idx + 1} | Actual: {actual_price:,.0f} | Predicted: {predicted_price:,.0f}",
        True, (200, 220, 210)
    )
    screen.blit(title_surf, (25, 14))
    screen.blit(info_surf, (25, 38))

    # Draw Column Titles safely above the bottom window border
    for l_idx, name in enumerate(layer_names):
        x = left_margin + l_idx * x_spacing
        lbl = small_font.render(name, True, (140, 180, 165))
        screen.blit(lbl, (x - lbl.get_width() // 2, HEIGHT - 28))

    # Draw Feature Names next to the 19 Input Nodes
    for i, (x, y) in enumerate(node_positions[0]):
        feat_lbl = label_font.render(wanted_features[i][:24], True, (160, 190, 175))
        screen.blit(feat_lbl, (x - feat_lbl.get_width() - 12, y - 6))

    # Draw Blended Connections on the Transparent Surface
    for l_idx, edges in enumerate(filtered_edges):
        src_coords = node_positions[l_idx]
        dst_coords = node_positions[l_idx + 1]
        src_acts = all_activations[l_idx]
        dst_acts = all_activations[l_idx + 1]

        for i, j, is_pos, norm_w in edges:
            is_firing = (abs(src_acts[i]) > 0.01 and abs(dst_acts[j]) > 0.01)
            alpha = int((45 + 165 * norm_w) if is_firing else (15 + 35 * norm_w))

            if is_pos:
                color = (40, 240, 170, alpha)
            else:
                color = (240, 75, 115, alpha)

            pygame.draw.line(line_surface, color, src_coords[i], dst_coords[j], 1)

    screen.blit(line_surface, (0, 0))

    # Draw All Neurons
    radii = [6, 2, 3, 5, 11]
    for l_idx, coords in enumerate(node_positions):
        acts = all_activations[l_idx]
        max_act = np.max(np.abs(acts)) + 1e-5
        r = radii[l_idx]

        for i, (x, y) in enumerate(coords):
            val = acts[i]
            brightness = min(abs(val) / max_act, 1.0)

            if val >= 0:
                fill_color = (40, int(65 + 190 * brightness), int(55 + 145 * brightness))
            else:
                fill_color = (int(65 + 190 * brightness), 45, int(55 + 95 * brightness))

            pygame.draw.circle(screen, fill_color, (x, y), r)
            if r >= 4:
                pygame.draw.circle(screen, (140, 200, 175), (x, y), r, 1)

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
