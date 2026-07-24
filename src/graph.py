import matplotlib.pyplot as plt
import numpy as np

# Data
# Specify the manually extracted variable lists.
features = ['mean_entropy', 'mean_margin', 'mean_logprob', 'std_logprob', 
            'max_entropy', 'refusal', 'min_logprob', 'length_tokens', 
            'min_margin', 'frac_low_logprob']
coefficients = [4.6, -2.5, -2.1, -0.5, -0.3, 0.3, 0.15, 0.12, -0.08, 0.02]

# Sort by impact
# Obtain array positions that map to smallest-to-largest absolute values.
sorted_indices = np.argsort(np.abs(coefficients))
# Recreate the lists arranged by those indices.
features = [features[i] for i in sorted_indices]
coefficients = [coefficients[i] for i in sorted_indices]

# Colors: Red (Hallucination), Green (Grounded)
# Create a hex color mapping via a list comprehension for high visual contrast.
colors = ['#e55039' if c > 0 else '#4baf50' for c in coefficients]

# Set very small figure size
# Establish physical dimensions and DPI appropriate for high-quality slide decks.
plt.figure(figsize=(4, 3), dpi=300) 
# Draw the actual bar chart horizontally.
bars = plt.barh(features, coefficients, color=colors, height=0.7)

# Remove the outer frame (spines) for a modern, clean look
for spine in plt.gca().spines.values():
    spine.set_visible(False)

# Add a vertical line at zero
# Mark the neutral boundary to visually anchor the left/right directions.
plt.axvline(0, color='black', linewidth=0.5, alpha=0.5)

# Formatting
# Set explicit fonts and styles for labels and grids.
plt.title('Feature Importance', fontsize=10, fontweight='bold', loc='left')
plt.xlabel('Coefficient', fontsize=8)
plt.xticks(fontsize=7)
plt.yticks(fontsize=7)
plt.grid(axis='x', linestyle=':', alpha=0.4)

# Place labels carefully to save space
for bar in bars:
    val = bar.get_width()
    # If the bar is too short, put label outside. If long, put it slightly offset.
    # Logic places the integer text label dynamically to prevent overlapping UI clutter.
    x_offset = 0.2 if val > 0 else -0.6
    plt.text(val + x_offset, bar.get_y() + bar.get_height()/2, 
             f'{val:.1f}', va='center', fontsize=7, fontweight='bold')

# Give extra room for labels
# Widen the rendered boundary window manually to fit labels.
plt.xlim(-4, 6) 
# Ensure padding removes any cutoffs before saving.
plt.tight_layout()

# Save the compact version
# Dump the active matplotlib memory to disk as a final image file.
plt.savefig('ultra_compact_graph.png', bbox_inches='tight', transparent=False)
plt.show()