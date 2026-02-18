-- ============================================================================
-- MASTER ORCHESTRATION PROCEDURE - PRODUCTION VERSION
-- Runs: SP1 (Data Collection) → SP2 (Preprocessing) → SP3 (Inference)
-- With comprehensive error handling, validation, logging, and monitoring
-- ============================================================================

CREATE OR REPLACE PROCEDURE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.RUN_SA_RISK_PIPELINE()
RETURNS VARCHAR
LANGUAGE SQL
EXECUTE AS CALLER  -- Use caller's permissions to access all required databases
AS
$$
DECLARE
    -- Variables
    session_id VARCHAR;
    start_time TIMESTAMP;
    step_start TIMESTAMP;
    step_end TIMESTAMP;
    step_duration FLOAT;
    step_status VARCHAR;
    step_message VARCHAR;
    final_status VARCHAR DEFAULT 'SUCCESS';
    error_message VARCHAR DEFAULT NULL;
    
    -- Procedure return values (JSON)
    sp1_result VARCHAR;
    sp2_result VARCHAR;
    sp3_result VARCHAR;
    
    -- Parsed values from JSON
    sp1_status VARCHAR;
    sp1_message VARCHAR;
    sp2_status VARCHAR;
    sp2_message VARCHAR;
    sp2_clusters INTEGER;
    sp3_status VARCHAR;
    sp3_message VARCHAR;
    sp3_predictions INTEGER;
    
    -- Counts for validation
    new_encounters_count INTEGER;
    clusters_count INTEGER;
    preprocessed_count INTEGER;
    predictions_count INTEGER;
    
    -- Control variables
    running_count INTEGER;
    source_table_check INTEGER;
BEGIN
    -- Set database and schema context for the session
    EXECUTE IMMEDIATE 'USE DATABASE CLINICAL_ANALYTICS_DATA_SCIENCE';
    EXECUTE IMMEDIATE 'USE SCHEMA SA_RISK_MODEL';
    
    -- Set statement timeout for this session (1 hour = 3600 seconds)
    EXECUTE IMMEDIATE 'ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = 3600';
    
    -- ========================================================================
    -- PRE-FLIGHT CHECKS
    -- ========================================================================
    
    start_time := CURRENT_TIMESTAMP();
    
    -- Check 1: Prevent overlapping runs
    BEGIN
        SELECT COUNT(*) INTO :running_count
        FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
        WHERE step_name = 'PIPELINE_START'
          AND step_status = 'RUNNING'
          AND start_time > DATEADD('hour', -2, CURRENT_TIMESTAMP()); -- Allow 2hr max for stuck processes
        
        IF (:running_count > 0) THEN
            -- Log the skip
            INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log (
                session_id, step_name, step_status, start_time, end_time, message
            )
            VALUES (
                'SKIPPED_' || TO_VARCHAR(CURRENT_TIMESTAMP(), 'YYYYMMDD_HH24MISS_FF3'),
                'PIPELINE_START',
                'SKIPPED',
                :start_time,
                CURRENT_TIMESTAMP(),
                'Pipeline already running. Skipping this execution to prevent conflicts.'
            );
            
            RETURN OBJECT_CONSTRUCT(
                'status', 'SKIPPED',
                'message', 'Pipeline already running. Skipping this execution.',
                'timestamp', CURRENT_TIMESTAMP()
            )::VARCHAR;
        END IF;
    EXCEPTION
        WHEN OTHER THEN
            -- If log table doesn't exist or has issues, proceed anyway
            NULL;
    END;
    
    -- Check 2: Verify critical source tables exist and are accessible
    BEGIN
        SELECT COUNT(*) INTO :source_table_check
        FROM INFORMATION_SCHEMA.TABLES
        WHERE TABLE_SCHEMA = 'SA_RISK_MODEL'
          AND TABLE_NAME IN ('NEW_ENCOUNTERS', 'PREPROCESSED_FEATURES', 'PREDICTIONS');
        
        IF (:source_table_check < 3) THEN
            RETURN OBJECT_CONSTRUCT(
                'status', 'PREFLIGHT_FAILED',
                'message', 'Required tables not accessible. Check database permissions and schema.',
                'tables_found', :source_table_check,
                'timestamp', CURRENT_TIMESTAMP()
            )::VARCHAR;
        END IF;
    EXCEPTION
        WHEN OTHER THEN
            RETURN OBJECT_CONSTRUCT(
                'status', 'PREFLIGHT_FAILED',
                'message', 'Unable to verify table accessibility: ' || SQLERRM,
                'timestamp', CURRENT_TIMESTAMP()
            )::VARCHAR;
    END;
    
    -- ========================================================================
    -- INITIALIZATION
    -- ========================================================================
    
    -- Log pipeline start (session_id will be added after SP1)
    INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log (
        session_id, step_name, step_status, start_time, message
    )
    VALUES (
        NULL, 
        'PIPELINE_START', 
        'RUNNING', 
        :start_time, 
        'Starting SA Risk Model pipeline (session_id will be assigned by SP1)'
    );
    
    -- ========================================================================
    -- STEP 1: DATA COLLECTION (SP1)
    -- ========================================================================
    
    step_start := CURRENT_TIMESTAMP();
    step_status := 'RUNNING';
    step_message := 'Collecting data from source tables...';
    
    INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log (
        session_id, step_name, step_status, start_time, message
    )
    VALUES (NULL, 'SP1_DATA_COLLECTION', :step_status, :step_start, :step_message);
    
    BEGIN
        -- Call SP1: Data Collection (returns JSON)
        CALL CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.SP1_COLLECT_DATA()
        INTO :sp1_result;
        
        -- Parse JSON response
        sp1_status := PARSE_JSON(:sp1_result):STATUS::VARCHAR;
        session_id := PARSE_JSON(:sp1_result):SESSION_ID::VARCHAR;
        sp1_message := PARSE_JSON(:sp1_result):MESSAGE::VARCHAR;
        
        -- Get record count
        BEGIN
            new_encounters_count := PARSE_JSON(:sp1_result):records_collected::INTEGER;
        EXCEPTION
            WHEN OTHER THEN
                SELECT COUNT(*) INTO :new_encounters_count
                FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.NEW_ENCOUNTERS
                WHERE SESSION_ID = :session_id;
        END;
        
        step_end := CURRENT_TIMESTAMP();
        step_duration := DATEDIFF('millisecond', :step_start, :step_end) / 1000.0;
        
        -- CRITICAL: Check if SP1 returned success
        IF (:sp1_status IS NULL OR :sp1_status != 'SUCCESS') THEN
            step_status := 'FAILED';
            final_status := 'FAILED';
            
            -- Generate fallback session_id if needed
            IF (:session_id IS NULL) THEN
                session_id := 'SESSION_FAILED_SP1_' || TO_VARCHAR(CURRENT_TIMESTAMP(), 'YYYYMMDD_HH24MISS_FF3');
            END IF;
            
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = 'FAILED',
                end_time = :step_end,
                duration_seconds = :step_duration,
                message = 'SP1 returned non-success status: ' || COALESCE(:sp1_message, 'Unknown error'),
                session_id = :session_id
            WHERE step_name = 'SP1_DATA_COLLECTION'
              AND session_id IS NULL
              AND start_time = :step_start;
            
            -- Update PIPELINE_START
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET session_id = :session_id,
                step_status = 'FAILED',
                end_time = :step_end,
                duration_seconds = DATEDIFF('millisecond', :start_time, :step_end) / 1000.0,
                message = 'Pipeline failed at SP1: ' || COALESCE(:sp1_message, 'Unknown error')
            WHERE step_name = 'PIPELINE_START'
              AND session_id IS NULL
              AND start_time = :start_time;
            
            -- Log alert
            INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_alerts (
                session_id, alert_type, severity, message, created_at
            )
            VALUES (
                :session_id, 
                'PIPELINE_FAILURE', 
                'CRITICAL', 
                'SP1 failed: ' || COALESCE(:sp1_message, 'Unknown error'),
                CURRENT_TIMESTAMP()
            );
            
            RETURN OBJECT_CONSTRUCT(
                'status', 'FAILED',
                'session_id', :session_id,
                'message', 'Pipeline stopped: SP1 failed - ' || COALESCE(:sp1_message, 'Unknown error'),
                'error_step', 'SP1_DATA_COLLECTION',
                'duration_seconds', ROUND(:step_duration, 2)
            )::VARCHAR;
        END IF;
        
        -- Validate data was actually collected
        IF (:new_encounters_count = 0) THEN
            step_status := 'NO_DATA';
            
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = 'NO_DATA',
                end_time = :step_end,
                duration_seconds = :step_duration,
                message = 'No new encounters to process. Pipeline completed with no work.',
                records_processed = 0,
                session_id = :session_id
            WHERE step_name = 'SP1_DATA_COLLECTION'
              AND session_id IS NULL
              AND start_time = :step_start;
            
            -- Update PIPELINE_START
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET session_id = :session_id,
                step_status = 'NO_DATA',
                end_time = :step_end,
                duration_seconds = DATEDIFF('millisecond', :start_time, :step_end) / 1000.0,
                message = 'Pipeline completed: No new data to process'
            WHERE step_name = 'PIPELINE_START'
              AND session_id IS NULL
              AND start_time = :start_time;
            
            RETURN OBJECT_CONSTRUCT(
                'status', 'NO_DATA',
                'session_id', :session_id,
                'message', 'No new encounters to process. Pipeline completed successfully with no work.',
                'timestamp', CURRENT_TIMESTAMP(),
                'duration_seconds', ROUND(:step_duration, 2)
            )::VARCHAR;
        END IF;
        
        -- Success - update log
        step_status := :sp1_status;
        step_message := 'Data collection completed. Session ID: ' || :session_id || 
                       '. ' || :sp1_message || ' (' || :new_encounters_count || ' encounters)';
        
        UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
        SET step_status = :step_status,
            end_time = :step_end,
            duration_seconds = :step_duration,
            message = :step_message,
            records_processed = :new_encounters_count,
            rows_per_second = ROUND(:new_encounters_count / NULLIF(:step_duration, 0), 2),
            session_id = :session_id
        WHERE step_name = 'SP1_DATA_COLLECTION'
          AND session_id IS NULL
          AND start_time = :step_start;
        
        -- Also update PIPELINE_START with session_id
        UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
        SET session_id = :session_id,
            message = 'Starting SA Risk Model pipeline with session_id: ' || :session_id
        WHERE step_name = 'PIPELINE_START'
          AND session_id IS NULL
          AND start_time = :start_time;
        
    EXCEPTION
        WHEN OTHER THEN
            step_end := CURRENT_TIMESTAMP();
            step_duration := DATEDIFF('millisecond', :step_start, :step_end) / 1000.0;
            error_message := 'Error: ' || SQLERRM || ' | State: ' || SQLSTATE || ' | Code: ' || SQLCODE;
            step_status := 'FAILED';
            final_status := 'FAILED';
            
            -- Generate fallback session_id for error tracking
            IF (:session_id IS NULL) THEN
                session_id := 'SESSION_FAILED_SP1_' || TO_VARCHAR(CURRENT_TIMESTAMP(), 'YYYYMMDD_HH24MISS_FF3');
            END IF;
            
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = :step_status,
                end_time = :step_end,
                duration_seconds = :step_duration,
                message = 'SP1 exception: ' || :error_message,
                sqlstate = SQLSTATE,
                sqlcode = SQLCODE,
                session_id = :session_id
            WHERE step_name = 'SP1_DATA_COLLECTION'
              AND session_id IS NULL
              AND start_time = :step_start;
            
            -- Update PIPELINE_START
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET session_id = :session_id,
                step_status = 'FAILED',
                end_time = :step_end,
                duration_seconds = DATEDIFF('millisecond', :start_time, :step_end) / 1000.0,
                message = 'Pipeline failed at SP1 with exception'
            WHERE step_name = 'PIPELINE_START'
              AND session_id IS NULL
              AND start_time = :start_time;
            
            -- Log alert
            INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_alerts (
                session_id, alert_type, severity, message, created_at
            )
            VALUES (
                :session_id, 
                'PIPELINE_EXCEPTION', 
                'CRITICAL', 
                'SP1 exception: ' || :error_message,
                CURRENT_TIMESTAMP()
            );
            
            RETURN OBJECT_CONSTRUCT(
                'status', 'FAILED',
                'session_id', :session_id,
                'message', 'Pipeline failed at SP1 with exception: ' || :error_message,
                'error_step', 'SP1_DATA_COLLECTION',
                'sqlstate', SQLSTATE,
                'sqlcode', SQLCODE
            )::VARCHAR;
    END;
    
    -- ========================================================================
    -- STEP 2: PREPROCESSING (SP2)
    -- ========================================================================
    
    step_start := CURRENT_TIMESTAMP();
    step_status := 'RUNNING';
    step_message := 'Preprocessing features...';
    
    INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log (
        session_id, step_name, step_status, start_time, message
    )
    VALUES (:session_id, 'SP2_PREPROCESSING', :step_status, :step_start, :step_message);
    
    BEGIN
        -- Call SP2: Preprocessing (returns JSON)
        CALL CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.SP2_PREPROCESS_ALL_IMPROVED(:session_id)
        INTO :sp2_result;
        
        -- Parse JSON response
        sp2_status := PARSE_JSON(:sp2_result):status::VARCHAR;
        sp2_message := PARSE_JSON(:sp2_result):message::VARCHAR;
        
        -- Try to get counts from JSON
        BEGIN
            sp2_clusters := PARSE_JSON(:sp2_result):clusters_created::INTEGER;
            preprocessed_count := PARSE_JSON(:sp2_result):records_preprocessed::INTEGER;
        EXCEPTION
            WHEN OTHER THEN
                -- Fallback to querying tables
                SELECT COUNT(DISTINCT cluster_id) INTO :clusters_count
                FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.temp_all_visits_with_cluster_ids
                WHERE session_id = :session_id;
                
                SELECT COUNT(*) INTO :preprocessed_count
                FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.preprocessed_features
                WHERE session_id = :session_id;
                
                sp2_clusters := :clusters_count;
        END;
        
        step_end := CURRENT_TIMESTAMP();
        step_duration := DATEDIFF('millisecond', :step_start, :step_end) / 1000.0;
        
        -- CRITICAL: Check if SP2 returned success
        IF (:sp2_status IS NULL OR :sp2_status != 'SUCCESS') THEN
            step_status := 'FAILED';
            final_status := 'FAILED';
            
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = 'FAILED',
                end_time = :step_end,
                duration_seconds = :step_duration,
                message = 'SP2 returned non-success status: ' || COALESCE(:sp2_message, 'Unknown error')
            WHERE session_id = :session_id 
              AND step_name = 'SP2_PREPROCESSING'
              AND start_time = :step_start;
            
            -- Update PIPELINE_START
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = 'FAILED',
                end_time = :step_end,
                duration_seconds = DATEDIFF('millisecond', :start_time, :step_end) / 1000.0,
                message = 'Pipeline failed at SP2: ' || COALESCE(:sp2_message, 'Unknown error')
            WHERE session_id = :session_id 
              AND step_name = 'PIPELINE_START';
            
            -- Log alert
            INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_alerts (
                session_id, alert_type, severity, message, created_at
            )
            VALUES (
                :session_id, 
                'PIPELINE_FAILURE', 
                'CRITICAL', 
                'SP2 failed: ' || COALESCE(:sp2_message, 'Unknown error'),
                CURRENT_TIMESTAMP()
            );
            
            -- Cleanup partial data
            BEGIN
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.NEW_ENCOUNTERS
                WHERE session_id = :session_id;
                
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.preprocessed_features
                WHERE session_id = :session_id;
                
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.temp_all_visits_with_cluster_ids
                WHERE session_id = :session_id;
            EXCEPTION
                WHEN OTHER THEN
                    NULL; -- Cleanup failure shouldn't block error return
            END;
            
            RETURN OBJECT_CONSTRUCT(
                'status', 'FAILED',
                'session_id', :session_id,
                'message', 'Pipeline stopped: SP2 failed - ' || COALESCE(:sp2_message, 'Unknown error'),
                'error_step', 'SP2_PREPROCESSING',
                'duration_seconds', ROUND(:step_duration, 2)
            )::VARCHAR;
        END IF;
        
        -- Validate preprocessing results
        IF (:preprocessed_count = 0 OR :sp2_clusters = 0) THEN
            step_status := 'DATA_QUALITY_ISSUE';
            final_status := 'FAILED';
            
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = 'DATA_QUALITY_ISSUE',
                end_time = :step_end,
                duration_seconds = :step_duration,
                message = 'SP2 completed but produced no valid results (Clusters: ' || :sp2_clusters || ', Records: ' || :preprocessed_count || ')',
                records_processed = :preprocessed_count
            WHERE session_id = :session_id 
              AND step_name = 'SP2_PREPROCESSING'
              AND start_time = :step_start;
            
            -- Update PIPELINE_START
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = 'FAILED',
                end_time = :step_end,
                duration_seconds = DATEDIFF('millisecond', :start_time, :step_end) / 1000.0,
                message = 'Pipeline failed: SP2 data quality issue'
            WHERE session_id = :session_id 
              AND step_name = 'PIPELINE_START';
            
            -- Log alert
            INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_alerts (
                session_id, alert_type, severity, message, created_at
            )
            VALUES (
                :session_id, 
                'DATA_QUALITY_ISSUE', 
                'HIGH', 
                'SP2 produced no valid results',
                CURRENT_TIMESTAMP()
            );
            
            RETURN OBJECT_CONSTRUCT(
                'status', 'FAILED',
                'session_id', :session_id,
                'message', 'Pipeline stopped: SP2 data quality issue - no valid preprocessing results',
                'error_step', 'SP2_PREPROCESSING',
                'clusters_created', :sp2_clusters,
                'records_preprocessed', :preprocessed_count
            )::VARCHAR;
        END IF;
        
        -- Success - update log
        step_status := :sp2_status;
        step_message := 'Preprocessing completed. ' || :sp2_message || 
                       ' (Clusters: ' || :sp2_clusters || ', Records: ' || :preprocessed_count || ')';
        
        UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
        SET step_status = :step_status,
            end_time = :step_end,
            duration_seconds = :step_duration,
            message = :step_message,
            records_processed = :preprocessed_count,
            rows_per_second = ROUND(:preprocessed_count / NULLIF(:step_duration, 0), 2)
        WHERE session_id = :session_id 
          AND step_name = 'SP2_PREPROCESSING'
          AND start_time = :step_start;
        
    EXCEPTION
        WHEN OTHER THEN
            step_end := CURRENT_TIMESTAMP();
            step_duration := DATEDIFF('millisecond', :step_start, :step_end) / 1000.0;
            error_message := 'Error: ' || SQLERRM || ' | State: ' || SQLSTATE || ' | Code: ' || SQLCODE;
            step_status := 'FAILED';
            final_status := 'FAILED';
            
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = :step_status,
                end_time = :step_end,
                duration_seconds = :step_duration,
                message = 'SP2 exception: ' || :error_message,
                sqlstate = SQLSTATE,
                sqlcode = SQLCODE
            WHERE session_id = :session_id 
              AND step_name = 'SP2_PREPROCESSING'
              AND start_time = :step_start;
            
            -- Update PIPELINE_START
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = 'FAILED',
                end_time = :step_end,
                duration_seconds = DATEDIFF('millisecond', :start_time, :step_end) / 1000.0,
                message = 'Pipeline failed at SP2 with exception'
            WHERE session_id = :session_id 
              AND step_name = 'PIPELINE_START';
            
            -- Log alert
            INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_alerts (
                session_id, alert_type, severity, message, created_at
            )
            VALUES (
                :session_id, 
                'PIPELINE_EXCEPTION', 
                'CRITICAL', 
                'SP2 exception: ' || :error_message,
                CURRENT_TIMESTAMP()
            );
            
            -- Cleanup partial data
            BEGIN
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.NEW_ENCOUNTERS
                WHERE session_id = :session_id;
                
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.preprocessed_features
                WHERE session_id = :session_id;
                
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.temp_all_visits_with_cluster_ids
                WHERE session_id = :session_id;
            EXCEPTION
                WHEN OTHER THEN
                    NULL; -- Cleanup failure shouldn't block error return
            END;
            
            RETURN OBJECT_CONSTRUCT(
                'status', 'FAILED',
                'session_id', :session_id,
                'message', 'Pipeline failed at SP2 with exception: ' || :error_message,
                'error_step', 'SP2_PREPROCESSING',
                'sqlstate', SQLSTATE,
                'sqlcode', SQLCODE
            )::VARCHAR;
    END;
    
    -- ========================================================================
    -- STEP 3: INFERENCE (SP3)
    -- ========================================================================
    
    step_start := CURRENT_TIMESTAMP();
    step_status := 'RUNNING';
    step_message := 'Running model inference...';
    
    INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log (
        session_id, step_name, step_status, start_time, message
    )
    VALUES (:session_id, 'SP3_INFERENCE', :step_status, :step_start, :step_message);
    
    BEGIN
        -- Call SP3: Inference (returns JSON)
        CALL CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.SP3_RUN_INFERENCE_EXACT(:session_id)
        INTO :sp3_result;
        
        -- Parse JSON response
        sp3_status := PARSE_JSON(:sp3_result):status::VARCHAR;
        sp3_message := PARSE_JSON(:sp3_result):message::VARCHAR;
        
        -- Try to get predictions count from JSON
        BEGIN
            sp3_predictions := PARSE_JSON(:sp3_result):predictions_made::INTEGER;
        EXCEPTION
            WHEN OTHER THEN
                -- Fallback to querying table
                SELECT COUNT(*) INTO :predictions_count
                FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.predictions
                WHERE session_id = :session_id;
                
                sp3_predictions := :predictions_count;
        END;
        
        step_end := CURRENT_TIMESTAMP();
        step_duration := DATEDIFF('millisecond', :step_start, :step_end) / 1000.0;
        
        -- CRITICAL: Check if SP3 returned success
        IF (:sp3_status IS NULL OR :sp3_status != 'SUCCESS') THEN
            step_status := 'FAILED';
            final_status := 'FAILED';
            
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = 'FAILED',
                end_time = :step_end,
                duration_seconds = :step_duration,
                message = 'SP3 returned non-success status: ' || COALESCE(:sp3_message, 'Unknown error')
            WHERE session_id = :session_id 
              AND step_name = 'SP3_INFERENCE'
              AND start_time = :step_start;
            
            -- Update PIPELINE_START
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = 'FAILED',
                end_time = :step_end,
                duration_seconds = DATEDIFF('millisecond', :start_time, :step_end) / 1000.0,
                message = 'Pipeline failed at SP3: ' || COALESCE(:sp3_message, 'Unknown error')
            WHERE session_id = :session_id 
              AND step_name = 'PIPELINE_START';
            
            -- Log alert
            INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_alerts (
                session_id, alert_type, severity, message, created_at
            )
            VALUES (
                :session_id, 
                'PIPELINE_FAILURE', 
                'CRITICAL', 
                'SP3 failed: ' || COALESCE(:sp3_message, 'Unknown error'),
                CURRENT_TIMESTAMP()
            );
            
            -- Cleanup partial data
            BEGIN
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.NEW_ENCOUNTERS
                WHERE session_id = :session_id;
                
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.preprocessed_features
                WHERE session_id = :session_id;
                
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.temp_all_visits_with_cluster_ids
                WHERE session_id = :session_id;
                
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.predictions
                WHERE session_id = :session_id;
            EXCEPTION
                WHEN OTHER THEN
                    NULL; -- Cleanup failure shouldn't block error return
            END;
            
            RETURN OBJECT_CONSTRUCT(
                'status', 'FAILED',
                'session_id', :session_id,
                'message', 'Pipeline stopped: SP3 failed - ' || COALESCE(:sp3_message, 'Unknown error'),
                'error_step', 'SP3_INFERENCE',
                'duration_seconds', ROUND(:step_duration, 2)
            )::VARCHAR;
        END IF;
        
        -- Validate inference results
        IF (:sp3_predictions = 0) THEN
            step_status := 'DATA_QUALITY_ISSUE';
            final_status := 'FAILED';
            
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = 'DATA_QUALITY_ISSUE',
                end_time = :step_end,
                duration_seconds = :step_duration,
                message = 'SP3 completed but produced no predictions',
                records_processed = 0
            WHERE session_id = :session_id 
              AND step_name = 'SP3_INFERENCE'
              AND start_time = :step_start;
            
            -- Update PIPELINE_START
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = 'FAILED',
                end_time = :step_end,
                duration_seconds = DATEDIFF('millisecond', :start_time, :step_end) / 1000.0,
                message = 'Pipeline failed: SP3 data quality issue'
            WHERE session_id = :session_id 
              AND step_name = 'PIPELINE_START';
            
            -- Log alert
            INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_alerts (
                session_id, alert_type, severity, message, created_at
            )
            VALUES (
                :session_id, 
                'DATA_QUALITY_ISSUE', 
                'HIGH', 
                'SP3 produced no predictions',
                CURRENT_TIMESTAMP()
            );
            
            RETURN OBJECT_CONSTRUCT(
                'status', 'FAILED',
                'session_id', :session_id,
                'message', 'Pipeline stopped: SP3 data quality issue - no predictions generated',
                'error_step', 'SP3_INFERENCE',
                'predictions_made', 0
            )::VARCHAR;
        END IF;
        
        -- Success - update log
        step_status := :sp3_status;
        step_message := 'Inference completed. ' || :sp3_message || 
                       ' (Predictions: ' || :sp3_predictions || ')';
        
        UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
        SET step_status = :step_status,
            end_time = :step_end,
            duration_seconds = :step_duration,
            message = :step_message,
            records_processed = :sp3_predictions,
            rows_per_second = ROUND(:sp3_predictions / NULLIF(:step_duration, 0), 2)
        WHERE session_id = :session_id 
          AND step_name = 'SP3_INFERENCE'
          AND start_time = :step_start;
        
    EXCEPTION
        WHEN OTHER THEN
            step_end := CURRENT_TIMESTAMP();
            step_duration := DATEDIFF('millisecond', :step_start, :step_end) / 1000.0;
            error_message := 'Error: ' || SQLERRM || ' | State: ' || SQLSTATE || ' | Code: ' || SQLCODE;
            step_status := 'FAILED';
            final_status := 'FAILED';
            
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = :step_status,
                end_time = :step_end,
                duration_seconds = :step_duration,
                message = 'SP3 exception: ' || :error_message,
                sqlstate = SQLSTATE,
                sqlcode = SQLCODE
            WHERE session_id = :session_id 
              AND step_name = 'SP3_INFERENCE'
              AND start_time = :step_start;
            
            -- Update PIPELINE_START
            UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
            SET step_status = 'FAILED',
                end_time = :step_end,
                duration_seconds = DATEDIFF('millisecond', :start_time, :step_end) / 1000.0,
                message = 'Pipeline failed at SP3 with exception'
            WHERE session_id = :session_id 
              AND step_name = 'PIPELINE_START';
            
            -- Log alert
            INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_alerts (
                session_id, alert_type, severity, message, created_at
            )
            VALUES (
                :session_id, 
                'PIPELINE_EXCEPTION', 
                'CRITICAL', 
                'SP3 exception: ' || :error_message,
                CURRENT_TIMESTAMP()
            );
            
            -- Cleanup partial data
            BEGIN
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.NEW_ENCOUNTERS
                WHERE session_id = :session_id;
                
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.preprocessed_features
                WHERE session_id = :session_id;
                
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.temp_all_visits_with_cluster_ids
                WHERE session_id = :session_id;
                
                DELETE FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.predictions
                WHERE session_id = :session_id;
            EXCEPTION
                WHEN OTHER THEN
                    NULL; -- Cleanup failure shouldn't block error return
            END;
            
            RETURN OBJECT_CONSTRUCT(
                'status', 'FAILED',
                'session_id', :session_id,
                'message', 'Pipeline failed at SP3 with exception: ' || :error_message,
                'error_step', 'SP3_INFERENCE',
                'sqlstate', SQLSTATE,
                'sqlcode', SQLCODE
            )::VARCHAR;
    END;
    
    -- ========================================================================
    -- PIPELINE COMPLETION
    -- ========================================================================
    
    step_end := CURRENT_TIMESTAMP();
    step_duration := DATEDIFF('millisecond', :start_time, :step_end) / 1000.0;
    
    -- Log pipeline completion
    UPDATE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
    SET step_status = :final_status,
        end_time = :step_end,
        duration_seconds = :step_duration,
        message = 'Pipeline completed successfully. Total predictions: ' || :sp3_predictions || 
                 ' | Encounters: ' || :new_encounters_count || 
                 ' | Clusters: ' || :sp2_clusters || 
                 ' | Preprocessed: ' || :preprocessed_count
    WHERE session_id = :session_id 
      AND step_name = 'PIPELINE_START';
    
    -- Log success alert (for monitoring dashboard)
    INSERT INTO CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_alerts (
        session_id, alert_type, severity, message, created_at
    )
    VALUES (
        :session_id, 
        'PIPELINE_SUCCESS', 
        'INFO', 
        'Pipeline completed successfully with ' || :sp3_predictions || ' predictions',
        CURRENT_TIMESTAMP()
    );
    
    -- Return JSON response
    RETURN OBJECT_CONSTRUCT(
        'status', 'SUCCESS',
        'session_id', :session_id,
        'duration_seconds', ROUND(:step_duration, 2),
        'encounters_collected', :new_encounters_count,
        'clusters_created', :sp2_clusters,
        'records_preprocessed', :preprocessed_count,
        'predictions_made', :sp3_predictions,
        'message', 'Pipeline completed successfully',
        'timestamp', CURRENT_TIMESTAMP()
    )::VARCHAR;
    
END;
$$;

-- ============================================================================
-- CREATE ALERT TABLE (if it doesn't exist)
-- ============================================================================

CREATE TABLE IF NOT EXISTS CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_alerts (
    alert_id NUMBER IDENTITY(1,1),
    session_id VARCHAR(100),
    alert_type VARCHAR(50),           -- PIPELINE_FAILURE, PIPELINE_EXCEPTION, DATA_QUALITY_ISSUE, PIPELINE_SUCCESS
    severity VARCHAR(20),              -- CRITICAL, HIGH, MEDIUM, LOW, INFO
    message VARCHAR(5000),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP(),
    acknowledged BOOLEAN DEFAULT FALSE,
    acknowledged_by VARCHAR(100),
    acknowledged_at TIMESTAMP
);

-- Optional: Create index on most common query pattern (if table grows large)
-- CREATE INDEX IF NOT EXISTS idx_pipeline_alerts_monitoring 
--     ON CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_alerts(acknowledged, severity, created_at);

-- Note: For small tables (<10k rows), Snowflake's micro-partitions are efficient enough without indexes.
-- Only add indexes if monitoring queries become slow as the table grows.

-- ============================================================================
-- ALTER LOG TABLE (add new columns if they don't exist)
-- ============================================================================

-- Note: Run these individually if the table already exists
-- ALTER TABLE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log 
--     ADD COLUMN IF NOT EXISTS rows_per_second FLOAT;
-- 
-- ALTER TABLE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log 
--     ADD COLUMN IF NOT EXISTS sqlstate VARCHAR(10);
-- 
-- ALTER TABLE CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log 
--     ADD COLUMN IF NOT EXISTS sqlcode INTEGER;

-- ============================================================================
-- MONITORING QUERIES
-- ============================================================================

-- Query 1: Check today's pipeline runs
-- SELECT 
--     session_id, 
--     step_name, 
--     step_status, 
--     ROUND(duration_seconds, 2) as duration_sec,
--     records_processed,
--     ROUND(rows_per_second, 2) as rows_per_sec,
--     message,
--     start_time
-- FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
-- WHERE DATE(start_time) = CURRENT_DATE()
-- ORDER BY start_time DESC;

-- Query 2: Get latest pipeline status
-- SELECT 
--     session_id,
--     step_status,
--     message,
--     start_time,
--     end_time,
--     ROUND(duration_seconds, 2) as duration_sec
-- FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
-- WHERE step_name = 'PIPELINE_START'
-- ORDER BY start_time DESC
-- LIMIT 1;

-- Query 3: Check for failures in last 24 hours
-- SELECT 
--     session_id,
--     step_name,
--     message,
--     sqlstate,
--     sqlcode,
--     start_time
-- FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
-- WHERE step_status = 'FAILED'
--   AND start_time > DATEADD('hour', -24, CURRENT_TIMESTAMP())
-- ORDER BY start_time DESC;

-- Query 4: View unacknowledged alerts
-- SELECT 
--     alert_id,
--     session_id,
--     alert_type,
--     severity,
--     message,
--     created_at
-- FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_alerts
-- WHERE acknowledged = FALSE
--   AND severity IN ('CRITICAL', 'HIGH')
-- ORDER BY created_at DESC;

-- Query 5: Performance metrics - average duration by step
-- SELECT 
--     step_name,
--     COUNT(*) as run_count,
--     ROUND(AVG(duration_seconds), 2) as avg_duration_sec,
--     ROUND(AVG(rows_per_second), 2) as avg_rows_per_sec,
--     ROUND(MAX(duration_seconds), 2) as max_duration_sec
-- FROM CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.pipeline_log
-- WHERE step_status = 'SUCCESS'
--   AND start_time > DATEADD('day', -30, CURRENT_TIMESTAMP())
-- GROUP BY step_name
-- ORDER BY step_name;

-- ============================================================================
-- TASK SCHEDULING (Example for Snowflake Task)
-- ============================================================================

-- CREATE OR REPLACE TASK CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.daily_sa_risk_pipeline
--     WAREHOUSE = YOUR_WAREHOUSE_NAME
--     SCHEDULE = 'USING CRON 0 2 * * * America/New_York'  -- Run at 2 AM EST daily
--     COMMENT = 'Daily execution of SA Risk Model pipeline'
-- AS
--     CALL CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.RUN_SA_RISK_PIPELINE();

-- Enable the task:
-- ALTER TASK CLINICAL_ANALYTICS_DATA_SCIENCE.SA_RISK_MODEL.daily_sa_risk_pipeline RESUME;

-- Check task history:
-- SELECT *
-- FROM TABLE(INFORMATION_SCHEMA.TASK_HISTORY(
--     SCHEDULED_TIME_RANGE_START => DATEADD('day', -7, CURRENT_TIMESTAMP()),
--     TASK_NAME => 'daily_sa_risk_pipeline'
-- ))
-- ORDER BY SCHEDULED_TIME DESC;
