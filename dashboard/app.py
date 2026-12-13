    rul = float(selected["Predicted RUL (Cycles)"])
    cycle = int(selected["Current Cycle"])
    status = get_engine_status(rul)

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.markdown("### Estimated remaining life")
        st.metric("Predicted RUL", f"{rul:.2f} cycles")
        progress = min(max(rul / 125, 0.0), 1.0)
        st.progress(progress, text="Position within the displayed 0–125 cycle range")
        st.caption("The progress bar is a visual scale for the model output, not a certified engine-life gauge.")
    with right:
        st.markdown("### Engine health category")
        status_badge(status)
        st.write("")
        st.metric("Engine number", int(selected_engine))
        st.metric("Current operating cycle", cycle)

    if status == "Critical":
        st.error("This engine falls within the project's Critical demonstration category (20 cycles or fewer).")
    elif status == "Warning":
        st.warning("This engine falls within the project's Warning demonstration category (21–50 cycles).")
    else:
        st.success("This engine falls within the project's Healthy demonstration category (more than 50 cycles).")

    st.info("These categories are illustrative project thresholds, not official aviation maintenance standards. Predictions are research estimates and should not be used as the sole basis for maintenance decisions.")


# ============================================================
# 10. SENSOR ANALYSIS
# ============================================================
def show_sensor_analysis(results, sensor_data):
    st.markdown('<div class="av-eyebrow">SENSOR INTELLIGENCE</div>', unsafe_allow_html=True)
    st.markdown("## Historical sensor analysis")
    st.caption("Explore how a selected sensor changed over the operating cycles recorded for an engine.")

    engine_options = sorted(results["Engine Number"].unique().tolist())
    controls1, controls2 = st.columns(2)
    with controls1:
        selected_engine = st.selectbox("Select engine", engine_options, key="sensor_engine_select")

    engine_history = sensor_data[sensor_data["unit_number"] == selected_engine].sort_values("time_in_cycles").copy()
    preferred_sensors = ["sensor_11", "sensor_4", "sensor_12", "sensor_7", "sensor_15"]
    sensor_options = [sensor for sensor in preferred_sensors if sensor in engine_history.columns]
    if not sensor_options:
        sensor_options = [column for column in engine_history.columns if column.startswith("sensor_")]

    if engine_history.empty or not sensor_options:
        st.info("No supported sensor readings are available for the selected engine.")
        return

    with controls2:
        selected_sensor = st.selectbox("Select sensor", sensor_options, key="sensor_choice_select")

    chart_data = engine_history[["time_in_cycles", selected_sensor]].copy()
    chart_data[selected_sensor] = pd.to_numeric(chart_data[selected_sensor], errors="coerce")
    chart_data = chart_data.dropna().set_index("time_in_cycles")
    if chart_data.empty:
        st.info("No valid readings are available for this sensor.")
        return

    st.markdown(f"### {selected_sensor.replace('_', ' ').title()} · Engine {int(selected_engine)}")
    st.line_chart(chart_data, color="#0F9D91", height=360)
    m1, m2, m3 = st.columns(3)
    m1.metric("Recorded readings", f"{len(chart_data):,}")
    m2.metric("Minimum reading", f"{chart_data[selected_sensor].min():.3f}")
    m3.metric("Maximum reading", f"{chart_data[selected_sensor].max():.3f}")
    st.caption("The chart displays historical sensor readings across the selected engine's recorded operating cycles. Sensor values are shown as recorded; no additional diagnosis is inferred here.")


# ============================================================
# 11. ENGINE RESULTS AND EXPORT
# ============================================================
def show_engine_results(results):
    st.markdown('<div class="av-eyebrow">PREDICTION REGISTER</div>', unsafe_allow_html=True)
    st.markdown("## Engine prediction results")
    st.caption("Review the latest prediction generated for each engine and export the results as a CSV file.")

    filter_col, search_col = st.columns([1, 1])
    with filter_col:
        status_filter = st.selectbox("Filter by health category", ["All", "Healthy", "Warning", "Critical"])
    with search_col:
        engine_search = st.text_input("Find engine number", placeholder="Enter an engine number")

    display_results = results.copy()
    if status_filter != "All":
        display_results = display_results[display_results["Health Status"] == status_filter]
    if engine_search.strip():
        if not engine_search.strip().isdigit():
            st.warning("Enter a whole-number engine identifier to search.")
            display_results = display_results.iloc[0:0]
        else:
            display_results = display_results[display_results["Engine Number"] == int(engine_search.strip())]

    st.caption(f"Showing {len(display_results):,} of {len(results):,} engines")
    st.dataframe(display_results, use_container_width=True, hide_index=True)

    csv_data = display_results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "↓  Download displayed results (CSV)",
        data=csv_data,
        file_name="engine_rul_predictions.csv",
        mime="text/csv",
        use_container_width=False,
    )


# ============================================================
# 12. APPLICATION ROUTING
# ============================================================
if st.session_state.page == "welcome":
    show_welcome_page()
else:
    show_dashboard()
