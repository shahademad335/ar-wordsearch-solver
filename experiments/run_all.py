
try:
    from experiments import compare_filters, compare_threshold, grid_eval, motion_blur
except ImportError:
    import common  
    import compare_filters, compare_threshold, grid_eval, motion_blur  

if __name__ == "__main__":
    for name, mod in [("FILTERS", compare_filters), ("THRESHOLD", compare_threshold), ("MOTION BLUR", motion_blur), ("T2 GRID", grid_eval)]:
        print(f"\n===================== {name} =====================")
        mod.run()
    print("\nDone. Results in results/ and results/figures/")
