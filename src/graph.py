# ============================================================================
# graph.py
# ----------------------------------------------------------------------------
# WHAT THIS FILE DOES (in simple words):
# This small script draws the "Feature Importance" bar chart used in the report.
# The hallucination classifier uses 10 features. Each feature has a number
# (called a "coefficient") that shows how strongly it pushes an answer towards
# "hallucination" or towards "grounded/correct".
#
# The script takes those 10 numbers, sorts them from weakest to strongest,
# colours them (red = pushes towards hallucination, green = pushes towards
# grounded), draws a horizontal bar chart, writes the value next to each bar,
# and finally saves the picture as "ultra_compact_graph.png".
#
# NOTE: the numbers below are typed in by hand (rounded), so they are a tidy
# version of the exact coefficients produced by train_classifier.py.
# ============================================================================

# Import matplotlib, the library that actually draws charts. "plt" is a short nickname.
import matplotlib.pyplot as plt
# Import numpy, a library for fast maths on lists of numbers. "np" is its nickname.
import numpy as np

# Data
# The list of the 10 feature names, written in the order we want to work with them.
features = ['mean_entropy', 'mean_margin', 'mean_logprob', 'std_logprob',
            'max_entropy', 'refusal', 'min_logprob', 'length_tokens',
            'min_margin', 'frac_low_logprob']
# The matching coefficient (importance value) for each feature above, in the same order.
# A positive number = pushes towards hallucination; a negative number = pushes towards grounded.
coefficients = [4.6, -2.5, -2.1, -0.5, -0.3, 0.3, 0.15, 0.12, -0.08, 0.02]

# Sort by impact
# Work out the order that would sort the features from smallest to largest IMPORTANCE
# (we use abs() = the size of the number, ignoring the + or - sign).
sorted_indices = np.argsort(np.abs(coefficients))
# Rebuild the feature-name list in that new sorted order.
features = [features[i] for i in sorted_indices]
# Rebuild the coefficient list in the same sorted order, so names and numbers stay matched.
coefficients = [coefficients[i] for i in sorted_indices]

# Colors: Red (Hallucination), Green (Grounded)
# For every coefficient, pick a colour: red if it is positive, green if it is negative.
colors = ['#e55039' if c > 0 else '#4baf50' for c in coefficients]

# Set very small figure size
# Create a new blank chart that is 4 inches wide by 3 inches tall, at high quality (300 dots per inch).
plt.figure(figsize=(4, 3), dpi=300)
# Draw the horizontal bars: one bar per feature, its length is the coefficient, coloured as chosen above.
bars = plt.barh(features, coefficients, color=colors, height=0.7)

# Remove the outer frame (spines) for a modern, clean look
# Loop over the four border lines around the chart...
for spine in plt.gca().spines.values():
    # ...and hide each one so the chart looks clean and modern.
    spine.set_visible(False)

# Add a vertical line at zero
# Draw a thin faint black vertical line at x = 0 to mark the boundary between red (right) and green (left).
plt.axvline(0, color='black', linewidth=0.5, alpha=0.5)

# Formatting
# Add the chart title, left-aligned, small and bold.
plt.title('Feature Importance', fontsize=10, fontweight='bold', loc='left')
# Label the horizontal axis as "Coefficient".
plt.xlabel('Coefficient', fontsize=8)
# Make the numbers along the bottom axis small (font size 7).
plt.xticks(fontsize=7)
# Make the feature names along the side axis small (font size 7).
plt.yticks(fontsize=7)
# Add faint dotted gridlines going up-and-down to make values easier to read.
plt.grid(axis='x', linestyle=':', alpha=0.4)

# Place labels carefully to save space
# Loop over each drawn bar so we can print its number next to it.
for bar in bars:
    # Get the length of this bar (which equals the coefficient value).
    val = bar.get_width()
    # If the bar is too short, put label outside. If long, put it slightly offset.
    # Choose how far to nudge the text label: a bit right for positive bars, further left for negative bars.
    x_offset = 0.2 if val > 0 else -0.6
    # Draw the number (rounded to 1 decimal place) next to the bar, vertically centred, small and bold.
    plt.text(val + x_offset, bar.get_y() + bar.get_height()/2,
             f'{val:.1f}', va='center', fontsize=7, fontweight='bold')

# Give extra room for labels
# Fix the visible range of the horizontal axis from -4 to 6 so the value labels are not cut off.
plt.xlim(-4, 6)
# Automatically tidy the spacing so nothing overlaps or gets clipped.
plt.tight_layout()

# Save the compact version
# Save the finished chart to an image file, trimming extra whitespace and keeping a solid (non-transparent) background.
plt.savefig('ultra_compact_graph.png', bbox_inches='tight', transparent=False)
# Open a window to show the chart on screen (useful when running the script by hand).
plt.show()
