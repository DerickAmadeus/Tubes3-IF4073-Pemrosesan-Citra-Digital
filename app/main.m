function main()
    % ==================================
    % INISIALISASI PATH & STATE APLIKASI
    % ==================================
    current_dir = fileparts(mfilename('fullpath'));
    root_dir    = fullfile(current_dir, '..');
    addpath(genpath(fullfile(root_dir, 'src')));
    
    appData = struct();
    appData.imgOrig     = [];
    appData.isGrayscale = false;
    
    % Cache Split and Merge
    appData.resSplitImg = [];
    appData.resImgOut   = []; 
    appData.resSplitMap = [];
    appData.resMergeMap = [];
    appData.numBlocks   = 0;
    appData.numRegions  = 0;
    
    % Cache Edge Detection
    appData.resEdgeMap  = [];
    appData.resEdgeMask = [];

    % Cache Deep Learning (model dimuat sekali saat pertama kali dipakai)
    appData.imgSource      = '';   % 'bsds' / 'camvid' : asal citra yang sedang dimuat
    appData.nets           = struct('unetpp', [], 'deeplab', []);
    appData.gtIdx          = [];
    appData.gtRgb          = [];
    appData.predIdx        = [];
    appData.predModelLabel = '';

    pathBSDS        = fullfile(root_dir, 'datasets', 'BSDS500_Tugas3_Test_8', 'bsds500_test_8');
    pathCamVid      = fullfile(root_dir, 'datasets', 'CamVid', 'CamVid_RGB');
    pathCamVidLabel = fullfile(root_dir, 'datasets', 'CamVid', 'CamVid_Label');
    pathSplitJson   = fullfile(root_dir, 'datasets', 'CamVid', 'split_60_20_20.json');

    % 11 kelas CamVid beserta warnanya (identik dengan predict_semantic.m & dataset.py)
    classNames = {'Sky', 'Building', 'Pole', 'Road', 'Pavement', 'Tree', ...
                  'SignSymbol', 'Fence', 'Car', 'Pedestrian', 'Bicyclist'};
    camvidCmap = [128 128 128; 128 0 0; 192 192 128; 128 64 128; 0 0 192; 128 128 0;
                  192 128 128; 64 64 128; 64 0 128; 64 64 0; 0 128 192] / 255;

    % =========================================================================
    % PEMBUATAN JENDELA UTAMA
    % =========================================================================
    fig = figure('Name', 'Segmentasi Citra dengan Deteksi Tepi, Split and Merge, dan Deep Learning', ...
                 'NumberTitle', 'off', 'MenuBar', 'none', 'Resize', 'off', ...
                 'Position', [50, 50, 1320, 680]);

    % -------------------------------------------------------------------------
    % PANEL KIRI: KONTROL & ANALISIS (Lebar 480)
    % -------------------------------------------------------------------------
    pnlLeft = uipanel('Parent', fig, 'Title', 'Panel Kontrol', ...
                      'FontWeight', 'bold', 'Units', 'pixels', 'Position', [10, 10, 480, 660]);

    pnlMeth = uipanel('Parent', pnlLeft, 'Title', 'Metode Segmentasi', ...
                     'FontWeight', 'bold', 'Units', 'pixels', 'Position', [10, 580, 458, 60]);
    metodeList = {'Split and Merge', 'Edge Detection', 'Semantic Segmentation (Deep Learning)'};
    popMethod = uicontrol('Parent', pnlMeth, 'Style', 'popupmenu', ...
                          'String', metodeList, 'Value', 1, ...
                          'Position', [10, 10, 430, 25], 'Callback', @methodChanged);

    pnlImg = uipanel('Parent', pnlLeft, 'Title', 'Input Citra Uji', ...
                     'FontWeight', 'bold', 'Units', 'pixels', 'Position', [10, 500, 458, 70]);
    uicontrol('Parent', pnlImg, 'Style', 'text', 'String', 'File:', ...
              'HorizontalAlignment', 'left', 'Position', [10, 18, 40, 20]);
    popFile = uicontrol('Parent', pnlImg, 'Style', 'popupmenu', 'String', {'-'}, ...
                        'Position', [50, 15, 290, 25]);
    uicontrol('Parent', pnlImg, 'Style', 'pushbutton', 'String', 'Muat Citra', ...
              'FontWeight', 'bold', 'Position', [350, 15, 95, 25], 'Callback', @(~,~) loadImage());

    % 3. Parameter Konfigurasi (Dinamis)
    pnlParams = uipanel('Parent', pnlLeft, 'Title', 'Parameter Konfigurasi', ...
                        'FontWeight', 'bold', 'Units', 'pixels', 'Position', [10, 310, 458, 180]);
    
    % --- KELOMPOK INPUT: SPLIT AND MERGE (Hybrid Input) ---
    txtThresh = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Threshold Std. Deviasi:', 'HorizontalAlignment', 'left', 'Position', [10, 135, 130, 20]);
    sldThresh = uicontrol('Parent', pnlParams, 'Style', 'slider', 'Min', 1, 'Max', 128, 'Value', 15, 'SliderStep', [1/127, 10/127], 'Position', [150, 135, 250, 20], 'Callback', @smSliderUpdate);
    editThreshVal = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '15', 'Position', [410, 135, 35, 22], 'Callback', @smTextUpdate);
    
    txtMinDim = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Min Dimensi Blok:', 'HorizontalAlignment', 'left', 'Position', [10, 105, 130, 20]);
    sldMinDim = uicontrol('Parent', pnlParams, 'Style', 'slider', 'Min', 2, 'Max', 128, 'Value', 4, 'SliderStep', [1/126, 10/126], 'Position', [150, 105, 250, 20], 'Callback', @smSliderUpdate);
    editMinDimVal = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '4', 'Position', [410, 105, 35, 22], 'Callback', @smTextUpdate);
    
    chkPseudo = uicontrol('Parent', pnlParams, 'Style', 'checkbox', 'String', 'Gunakan Mode Warna Acak', ...
                          'Position', [10, 50, 300, 20], 'Callback', @(~,~) updateVisuals(true));
                          
    groupSplitMerge = [txtThresh, sldThresh, editThreshVal, txtMinDim, sldMinDim, editMinDimVal, chkPseudo];

    % --- KELOMPOK INPUT: EDGE DETECTION (Hybrid Input) ---
    txtOp = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Operator:', 'HorizontalAlignment', 'left', 'Position', [10, 135, 60, 20]);
    popEdgeOp = uicontrol('Parent', pnlParams, 'Style', 'popupmenu', 'String', {'Sobel', 'Prewitt', 'Roberts', 'Laplace', 'LoG', 'Canny'}, 'Position', [80, 135, 100, 22], 'Callback', @edgeOpChanged);
    
    txtSigma = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Sigma:', 'HorizontalAlignment', 'left', 'Position', [190, 135, 40, 20], 'Visible', 'off');
    sldSigma = uicontrol('Parent', pnlParams, 'Style', 'slider', 'Min', 0.1, 'Max', 10, 'Value', 1.4, 'Position', [240, 135, 150, 20], 'Visible', 'off', 'Callback', @edgeInputChanged);
    editSigmaVal = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '1.4', 'Position', [400, 135, 35, 22], 'Visible', 'off', 'Callback', @edgeTextUpdate);
    
    txtVariant = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Kernel:', 'HorizontalAlignment', 'left', 'Position', [10, 105, 70, 20], 'Visible', 'off');
    matrixList = {'[1 1 1; 1 -8 1; 1 1 1]', '[0 1 0; 1 -4 1; 0 1 0]', '[-1 -1 -1; -1 8 -1; -1 -1 -1]', '[0 -1 0; -1 4 -1; 0 -1 0]', 'Custom Kernel...'};
    popVariant = uicontrol('Parent', pnlParams, 'Style', 'popupmenu', 'String', matrixList, 'Position', [80, 105, 170, 22], 'Visible', 'off', 'Callback', @variantChanged);
    
    txtCustomK = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Input Kernel:', 'HorizontalAlignment', 'left', 'Position', [260, 105, 75, 20], 'Visible', 'off');
    editCustomK = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '[1 2 1; 2 -12 2; 1 2 1]', 'Position', [340, 105, 100, 22], 'Visible', 'off', 'Callback', @edgeInputChanged);    
    
    txtSegThresh = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Thresholding:', 'HorizontalAlignment', 'left', 'Position', [10, 75, 80, 20]);
    popSegThresh = uicontrol('Parent', pnlParams, 'Style', 'popupmenu', 'String', {'Otsu', 'Percentile', 'Manual'}, 'Position', [90, 75, 90, 22], 'Callback', @edgeSegThreshChanged);
    
    txtSegVal = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Nilai (0-100):', 'HorizontalAlignment', 'left', 'Position', [190, 75, 80, 20], 'Visible', 'off');
    sldSegVal = uicontrol('Parent', pnlParams, 'Style', 'slider', 'Min', 0, 'Max', 100, 'Value', 90, 'SliderStep', [1/100, 10/100], 'Position', [270, 75, 120, 20], 'Visible', 'off', 'Callback', @edgeInputChanged);
    editSegVal = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '90', 'Position', [400, 75, 35, 22], 'Visible', 'off', 'Callback', @edgeTextUpdate);
    
    txtSeRadius = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Close Radius:', 'HorizontalAlignment', 'left', 'Position', [10, 45, 80, 20]);
    sldSeRadius = uicontrol('Parent', pnlParams, 'Style', 'slider', 'Min', 1, 'Max', 20, 'Value', 3, 'SliderStep', [1/19, 5/19], 'Position', [90, 45, 80, 20], 'Callback', @edgeInputChanged);
    editSeRadius = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '3', 'Position', [180, 45, 35, 22], 'Callback', @edgeTextUpdate);
    
    txtMinArea = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Min Area (px):', 'HorizontalAlignment', 'left', 'Position', [225, 45, 80, 20]);
    sldMinArea = uicontrol('Parent', pnlParams, 'Style', 'slider', 'Min', 0, 'Max', 5000, 'Value', 500, 'SliderStep', [50/5000, 500/5000], 'Position', [305, 45, 90, 20], 'Callback', @edgeInputChanged);
    editMinArea = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '500', 'Position', [405, 45, 40, 22], 'Callback', @edgeTextUpdate);
    
    groupEdge = [txtOp, popEdgeOp, txtSigma, sldSigma, editSigmaVal, txtVariant, popVariant, txtCustomK, editCustomK, ...
                 txtSegThresh, popSegThresh, txtSegVal, sldSegVal, editSegVal, txtSeRadius, sldSeRadius, editSeRadius, txtMinArea, sldMinArea, editMinArea];

    % --- KELOMPOK INPUT: DEEP LEARNING CNN ---
    cnnModelKeys = {'unetpp', 'deeplab'};
    txtCnnModel = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Model CNN:', 'HorizontalAlignment', 'left', 'Position', [10, 135, 80, 20]);
    popCnnModel = uicontrol('Parent', pnlParams, 'Style', 'popupmenu', 'String', {'U-Net++ (ResNet34)', 'DeepLabV3+ (ResNet34)'}, ...
                            'Position', [90, 135, 200, 22], 'Callback', @cnnModelChanged);
    chkOverlay = uicontrol('Parent', pnlParams, 'Style', 'checkbox', 'String', 'Tampilkan prediksi sebagai overlay di atas citra asli', ...
                           'Position', [10, 105, 400, 20], 'Callback', @(~,~) updateVisuals(false));
    txtEvalScope = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Evaluasi:', 'HorizontalAlignment', 'left', 'Position', [10, 75, 60, 20]);
    popEvalScope = uicontrol('Parent', pnlParams, 'Style', 'popupmenu', 'String', {'Test set (20%)', 'Seluruh dataset (701 citra)'}, ...
                             'Position', [70, 75, 200, 22]);
    btnEval = uicontrol('Parent', pnlParams, 'Style', 'pushbutton', 'String', 'Evaluasi Model', 'FontWeight', 'bold', ...
                        'Position', [280, 73, 165, 26], 'Callback', @(~,~) evaluateDataset());
    txtCnnInfo = uicontrol('Parent', pnlParams, 'Style', 'text', 'HorizontalAlignment', 'left', 'Position', [10, 8, 438, 58], ...
                           'String', {'Daftar file berisi citra test set CamVid (split_60_20_20.json).', ...
                                      'Model ONNX dimuat saat pertama kali dipakai (sekitar 20 detik), setelah itu tersimpan di memori.'});
    groupCNN = [txtCnnModel, popCnnModel, chkOverlay, txtEvalScope, popEvalScope, btnEval, txtCnnInfo];

    % 4. Tombol Eksekusi
    btnProcess = uicontrol('Parent', pnlLeft, 'Style', 'pushbutton', 'String', 'Proses Segmentasi', ...
                           'FontWeight', 'bold', 'BackgroundColor', [0.15 0.55 0.25], 'ForegroundColor', 'white', ...
                           'Position', [10, 260, 220, 40], 'Enable', 'off', 'Callback', @(~,~) processSegmentation());
    btnReset = uicontrol('Parent', pnlLeft, 'Style', 'pushbutton', 'String', 'Reset Kanvas', ...
                         'FontWeight', 'bold', 'BackgroundColor', [0.75 0.2 0.2], 'ForegroundColor', 'white', ...
                         'Position', [248, 260, 220, 40], 'Enable', 'off', 'Callback', @(~,~) resetCanvas());

    % 5. Status & Metrik Hasil
    pnlStatus = uipanel('Parent', pnlLeft, 'Title', 'Informasi & Metrik Hasil', ...
                        'FontWeight', 'bold', 'Units', 'pixels', 'Position', [10, 10, 458, 240]);
    lblFileInfo = uicontrol('Parent', pnlStatus, 'Style', 'text', 'String', 'File: -', 'HorizontalAlignment', 'left', 'FontWeight', 'bold', 'Position', [10, 200, 438, 18]);
    lblDimInfo  = uicontrol('Parent', pnlStatus, 'Style', 'text', 'String', 'Dimensi: -', 'HorizontalAlignment', 'left', 'Position', [10, 180, 438, 18]);
    tblMetrics  = uitable('Parent', pnlStatus, 'ColumnName', {'Parameter', 'Nilai'}, 'ColumnWidth', {220, 190}, 'RowName', [], 'Position', [10, 10, 435, 155]);

    % -------------------------------------------------------------------------
    % PANEL KANAN: VISUALISASI (Lebar 810)
    % -------------------------------------------------------------------------
    pnlRight = uipanel('Parent', fig, 'Title', 'Visualisasi Hasil Segmentasi', ...
                       'FontWeight', 'bold', 'Units', 'pixels', 'Position', [500, 10, 810, 660]);

    axOrig  = axes('Parent', pnlRight, 'Position', [0.03, 0.35, 0.29, 0.45]);
    axSplit = axes('Parent', pnlRight, 'Position', [0.35, 0.35, 0.29, 0.45]);
    axMerge = axes('Parent', pnlRight, 'Position', [0.68, 0.35, 0.29, 0.45]);
    axMask  = axes('Parent', pnlRight, 'Position', [0.04, 0.05, 0.43, 0.38], ...
                   'Visible', 'off', 'PickableParts', 'none');
    
    axis([axOrig axSplit axMerge axMask], 'off');
    title(axOrig, 'Citra Asli');
    title(axSplit, 'Tahap 1 (Menunggu)');
    title(axMerge, 'Tahap 2 (Menunggu)');

    axtoolbar(axOrig, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
    axtoolbar(axSplit, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
    axtoolbar(axMerge, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
    axtoolbar(axMask, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});

    % Legenda warna 11 kelas CamVid (hanya tampil pada mode Deep Learning)
    pnlLegend = uipanel('Parent', pnlRight, 'Title', 'Legenda Kelas CamVid (Hitam = Void / tidak berlabel)', ...
                        'FontWeight', 'bold', 'Units', 'pixels', 'Position', [15, 20, 778, 110], 'Visible', 'off');
    for iLegend = 1:numel(classNames)
        legX = 15 + mod(iLegend-1, 6) * 125;
        legY = 52 - floor((iLegend-1) / 6) * 35;
        uicontrol('Parent', pnlLegend, 'Style', 'text', 'String', '', ...
                  'BackgroundColor', camvidCmap(iLegend,:), 'Position', [legX, legY, 22, 20]);
        uicontrol('Parent', pnlLegend, 'Style', 'text', 'String', classNames{iLegend}, ...
                  'HorizontalAlignment', 'left', 'Position', [legX + 28, legY, 90, 18]);
    end

    % Tampilan hasil evaluasi keseluruhan (menutupi area citra saat aktif)
    appData.lastEval = [];
    pnlEvalView = uipanel('Parent', pnlRight, 'BorderType', 'none', 'Units', 'normalized', ...
                          'Position', [0, 0, 1, 0.94], 'Visible', 'off');
    lblEvalHeader = uicontrol('Parent', pnlEvalView, 'Style', 'text', 'String', '', 'FontWeight', 'bold', ...
                              'FontSize', 10, 'Units', 'normalized', 'Position', [0.01, 0.93, 0.98, 0.05]);
    pnlEvalBar  = uipanel('Parent', pnlEvalView, 'BorderType', 'none', 'Units', 'normalized', 'Position', [0, 0, 0.40, 0.92]);
    pnlEvalConf = uipanel('Parent', pnlEvalView, 'BorderType', 'none', 'Units', 'normalized', 'Position', [0.40, 0, 0.60, 0.92]);

    % Tombol berpindah antara tampilan citra dan hasil evaluasi (muncul setelah evaluasi)
    btnEvalView = uicontrol('Parent', pnlRight, 'Style', 'pushbutton', 'String', 'Tampilkan Hasil Evaluasi', ...
                            'FontWeight', 'bold', 'Units', 'normalized', 'Position', [0.70, 0.945, 0.29, 0.045], ...
                            'Visible', 'off', 'Callback', @(~,~) showEvalView(strcmp(get(pnlEvalView, 'Visible'), 'off')));

    % Set Default Visibilitas Awal
    set(groupSplitMerge, 'Visible', 'on');
    set(groupEdge, 'Visible', 'off');
    set(groupCNN, 'Visible', 'off');

    refreshDirectories();

    % =========================================================================
    % FUNGSI-FUNGSI LOGIKA (CALLBACKS)
    % =========================================================================
    
    % --- Callback Slider Split & Merge ---
    function smSliderUpdate(~, ~)
        set(editThreshVal, 'String', num2str(round(get(sldThresh, 'Value'))));
        set(editMinDimVal, 'String', num2str(round(get(sldMinDim, 'Value'))));
    end

    function smTextUpdate(src, ~)
        valStr = get(src, 'String');
        valNum = str2double(valStr);
        
        if src == editThreshVal
            targetSld = sldThresh;
        else
            targetSld = sldMinDim;
        end
        
        minVal = get(targetSld, 'Min');
        maxVal = get(targetSld, 'Max');
        
        if isnan(valNum)
            set(src, 'String', num2str(get(targetSld, 'Value')));
        elseif valNum < minVal
            set(src, 'String', num2str(minVal));
            set(targetSld, 'Value', minVal);
        elseif valNum > maxVal
            set(src, 'String', num2str(maxVal));
            set(targetSld, 'Value', maxVal);
        else 
            set(src, 'String', num2str(round(valNum)));
            set(targetSld, 'Value', round(valNum));
        end
    end

    % --- Callbacks Edge Detection (Visibilitas & Validation) ---
    function edgeOpChanged(~, ~)
        valOps = get(popEdgeOp, 'Value');
        % 4: Laplace, 5: LoG, 6: Canny
        if valOps == 5 || valOps == 6
            set([txtSigma, sldSigma, editSigmaVal], 'Visible', 'on');
        else
            set([txtSigma, sldSigma, editSigmaVal], 'Visible', 'off');
        end
        
        if valOps == 4 || valOps == 5
            set([txtVariant, popVariant], 'Visible', 'on');
            % LoG sekarang diizinkan memakai Custom Kernel
        else
            set([txtVariant, popVariant, txtCustomK, editCustomK], 'Visible', 'off');
        end
        variantChanged(); 
    end

    function variantChanged(~, ~)
        if strcmp(get(popVariant, 'Visible'), 'on') && get(popVariant, 'Value') == 5
            set([txtCustomK, editCustomK], 'Visible', 'on');
        else
            set([txtCustomK, editCustomK], 'Visible', 'off');
        end
        edgeInputChanged();
    end

    function edgeSegThreshChanged(~, ~)
        valThresh = get(popSegThresh, 'Value');
        if valThresh == 2 % Percentile
            set(txtSegVal, 'String', 'Nilai (0-100):', 'Visible', 'on');
            set(sldSegVal, 'Max', 100, 'Value', min(get(sldSegVal, 'Value'), 100), 'SliderStep', [1/100, 10/100], 'Visible', 'on');
            set(editSegVal, 'String', num2str(round(get(sldSegVal, 'Value'))), 'Visible', 'on');
        elseif valThresh == 3 % Manual
            set(txtSegVal, 'String', 'Nilai (0-255):', 'Visible', 'on');
            set(sldSegVal, 'Max', 255, 'SliderStep', [1/255, 10/255], 'Visible', 'on');
            set(editSegVal, 'Visible', 'on');
        else % Otsu
            set([txtSegVal, sldSegVal, editSegVal], 'Visible', 'off');
        end
        edgeInputChanged();
    end

    % --- Validasi Teks Manual (Hybrid UI) Edge Detection ---
    function edgeTextUpdate(src, ~)
        valStr = get(src, 'String');
        valNum = str2double(valStr);
        
        if src == editSigmaVal
            targetSld = sldSigma; isFloat = true;
        elseif src == editSegVal
            targetSld = sldSegVal; isFloat = false;
        elseif src == editSeRadius
            targetSld = sldSeRadius; isFloat = false;
        else
            targetSld = sldMinArea; isFloat = false;
        end
        
        minVal = get(targetSld, 'Min');
        maxVal = get(targetSld, 'Max');
        
        % Validasi Input
        if isnan(valNum)
            valNum = get(targetSld, 'Value');
        elseif valNum < minVal
            valNum = minVal;
        elseif valNum > maxVal
            valNum = maxVal;
        end
        
        if ~isFloat
            valNum = round(valNum);
            set(src, 'String', num2str(valNum));
        else
            set(src, 'String', sprintf('%.1f', valNum));
        end
        
        set(targetSld, 'Value', valNum);
        edgeInputChanged(); % Trigger update visuals
    end

    % --- Fungsi Update Slider ke Teks & Eksekusi Otomatis ---
    function edgeInputChanged(~, ~)
        % Perbarui Text Box dari Slider
        set(editSigmaVal, 'String', sprintf('%.1f', get(sldSigma, 'Value')));
        set(editSegVal, 'String', num2str(round(get(sldSegVal, 'Value'))));
        set(editSeRadius, 'String', num2str(round(get(sldSeRadius, 'Value'))));
        set(editMinArea, 'String', num2str(round(get(sldMinArea, 'Value'))));
        
        % Jalankan pemrosesan otomatis jika citra tersedia
        if ~isempty(appData.imgOrig)
            processEdgeDetectionAuto();
        end
    end

    function setAxesLayout(isEdgeMode)
        if isEdgeMode
            % Tata letak 2x2 khusus Edge Detection
            set(axOrig,  'Position', [0.04, 0.51, 0.43, 0.38]);
            set(axSplit, 'Position', [0.53, 0.51, 0.43, 0.38]);
            set(axMask,  'Position', [0.04, 0.05, 0.43, 0.38], 'PickableParts', 'all');
            set(axMerge, 'Position', [0.53, 0.05, 0.43, 0.38]);
        else
            % Tata letak 1x3 untuk Split and Merge & Deep Learning
            set(axOrig,  'Position', [0.03, 0.35, 0.29, 0.45]);
            set(axSplit, 'Position', [0.35, 0.35, 0.29, 0.45]);
            set(axMerge, 'Position', [0.68, 0.35, 0.29, 0.45]);
            cla(axMask, 'reset');
            axis(axMask, 'off');
            title(axMask, '');
            set(axMask, 'Visible', 'off', 'PickableParts', 'none');
        end
    end

    % --- Transisi Modul Utama ---
    function methodChanged(~, ~)
        val = get(popMethod, 'Value');
        refreshDirectories();

        % Citra BSDS dan CamVid tidak saling dipakai: kosongkan citra jika dataset berganti
        newSource = 'bsds'; if val == 3, newSource = 'camvid'; end
        if ~strcmp(appData.imgSource, newSource)
            clearLoadedImage();
        end

        set(groupSplitMerge, 'Visible', 'off');
        set(groupEdge, 'Visible', 'off');
        set(groupCNN, 'Visible', 'off');
        set(pnlLegend, 'Visible', 'off');
        set(btnEvalView, 'Visible', 'off');
        
        if val == 1
            setAxesLayout(false);
            set(groupSplitMerge, 'Visible', 'on');
            set(btnProcess, 'Visible', 'on'); 
            title(axSplit, 'Tahap Split (Menunggu)');
            title(axMerge, 'Tahap Merge (Menunggu)');
            resetCanvas();
            
        elseif val == 2
            setAxesLayout(true);
            set(groupEdge, 'Visible', 'on');
            set(btnProcess, 'Visible', 'off'); 
            title(axSplit, 'Edge Map (Menunggu)');
            title(axMerge, 'Segmented Object (Menunggu)');
            
            set(popEdgeOp, 'Value', 1); 
            set(popSegThresh, 'Value', 1); 
            
            edgeOpChanged();
            edgeSegThreshChanged();
            
            if ~isempty(appData.imgOrig)
                processEdgeDetectionAuto(); 
            else
                resetCanvas();
            end
            
        elseif val == 3
            setAxesLayout(false);
            set(groupCNN, 'Visible', 'on');
            set(pnlLegend, 'Visible', 'on');
            set(btnProcess, 'Visible', 'on');
            resetCanvas();
            if ~isempty(appData.lastEval)
                set(btnEvalView, 'Visible', 'on');
            end
        end
    end

    function clearLoadedImage()
        appData.imgOrig   = [];
        appData.imgSource = '';
        appData.gtIdx     = [];
        appData.gtRgb     = [];
        appData.predIdx   = [];
        cla(axOrig, 'reset');
        axis(axOrig, 'off');
        title(axOrig, 'Citra Asli');
        axtoolbar(axOrig, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
        set(lblFileInfo, 'String', 'File: -');
        set(lblDimInfo, 'String', 'Dimensi: -');
        set([btnProcess, btnReset], 'Enable', 'off');
    end

    function cnnModelChanged(~, ~)
        % Hasil prediksi lama tidak berlaku lagi untuk model yang baru dipilih
        appData.predIdx = [];
        set(tblMetrics, 'Data', cell(0,2));
        updateVisuals(false);
    end

    function refreshDirectories()
        val = get(popMethod, 'Value');
        if val == 1 || val == 2
            targetDir = pathBSDS;
        else
            targetDir = pathCamVid;
        end
        
        if ~exist(targetDir, 'dir')
            set(popFile, 'String', {'[Folder Dataset Tidak Ditemukan]'}, 'Value', 1);
            return;
        end
        
        % BSDS500 berformat .jpg, CamVid berformat .png
        if val == 3
            f = dir(fullfile(targetDir, '*.png'));
        else
            f = dir(fullfile(targetDir, '*.jpg'));
        end
        fNames = {f(~[f.isdir]).name}';
        fNames = fNames(~startsWith(fNames, '.'));

        % CamVid: tampilkan hanya citra test set agar pengujian tidak memakai data latih
        if val == 3
            fNames = listCamvidImages(true);
        end

        if isempty(fNames)
            fNames = {'(Tidak ada file citra)'};
        end
        set(popFile, 'String', fNames, 'Value', 1);
    end

    % Daftar nama file citra CamVid; testOnly = true -> hanya test set dari split_60_20_20.json
    function names = listCamvidImages(testOnly)
        f = dir(fullfile(pathCamVid, '*.png'));
        names = {f(~[f.isdir]).name}';
        if testOnly && ~isempty(names) && isfile(pathSplitJson)
            splitData = jsondecode(fileread(pathSplitJson));
            [~, stems] = cellfun(@fileparts, names, 'UniformOutput', false);
            inTest = ismember(stems, splitData.test);
            if any(inTest)
                names = names(inTest);
            end
        end
    end

    function loadImage()
        files = get(popFile, 'String');
        fileSelected = files{get(popFile, 'Value')};
        
        if startsWith(fileSelected, '[') || startsWith(fileSelected, '('), return; end
        
        val = get(popMethod, 'Value');
        if val == 1 || val == 2
            imgPath = fullfile(pathBSDS, fileSelected);
        else
            imgPath = fullfile(pathCamVid, fileSelected);
        end

        try
            img = imread(imgPath);
            appData.imgOrig = img;
            appData.isGrayscale = (size(img, 3) == 1);
            
            typeStr = 'RGB'; if appData.isGrayscale, typeStr = 'Grayscale'; end
            set(lblFileInfo, 'String', ['File: ', fileSelected]);
            set(lblDimInfo, 'String', sprintf('Dimensi: %d x %d px (%s)', size(img,1), size(img,2), typeStr));
            
            resetCanvas();
            axis(axOrig, 'on'); imshow(img, 'Parent', axOrig); title(axOrig, 'Citra Asli');
            axtoolbar(axOrig, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
            set([btnProcess, btnReset], 'Enable', 'on');

            if val == 2
                appData.imgSource = 'bsds';
                processEdgeDetectionAuto();
            elseif val == 3
                % Muat label ground truth pasangan citra (<nama>_L.png) lalu petakan ke 11 kelas
                appData.imgSource = 'camvid';
                appData.gtIdx = [];
                appData.gtRgb = [];
                [~, stem] = fileparts(fileSelected);
                lblPath = fullfile(pathCamVidLabel, [stem '_L.png']);
                if isfile(lblPath)
                    [appData.gtIdx, appData.gtRgb] = rgb_to_camvid11(imread(lblPath));
                end
                updateVisuals(false);
            else
                appData.imgSource = 'bsds';
            end
        catch ME
            errordlg(['Gagal memuat citra: ', ME.message], 'Error IO');
        end
    end

    % --- FUNGSI EKSEKUSI MANUAL (TOMBOL PROSES SEGMENTASI) ---
    function processSegmentation()
        if isempty(appData.imgOrig), return; end
        valMethod = get(popMethod, 'Value');

        if valMethod == 1
            thresh = round(get(sldThresh, 'Value'));
            minDim = round(get(sldMinDim, 'Value'));

            set(fig, 'Pointer', 'watch'); drawnow;
            try
                tStart = tic;
                [segImg, mergeMap, splitMap] = split_merge(appData.imgOrig, thresh, minDim);
                elapsed = toc(tStart);

                appData.resSplitMap = splitMap;
                appData.resMergeMap = mergeMap;
                appData.resSplitImg = reconstructMeanImage(appData.imgOrig, splitMap);
                appData.resImgOut   = segImg;
                appData.numBlocks   = max(splitMap(:));
                appData.numRegions  = max(mergeMap(:));

                dataMetrik = {
                    'Threshold Std. Deviasi', num2str(thresh);
                    'Min Dimensi Blok', num2str(minDim);
                    'Jumlah Blok (Split)', num2str(appData.numBlocks);
                    'Jumlah Region (Merge)', num2str(appData.numRegions);
                    'Waktu Proses', sprintf('%.3f detik', elapsed)
                };
                set(tblMetrics, 'Data', dataMetrik);
                updateVisuals(false);
            catch ME
                errordlg(['Gagal menjalankan Split and Merge: ', ME.message], 'Error Proses');
            end
            set(fig, 'Pointer', 'arrow');

        elseif valMethod == 3
            processSemantic();
        end
    end

    % --- FUNGSI EKSEKUSI SEGMENTASI SEMANTIK (CNN ONNX) ---
    function processSemantic()
        modelIdx   = get(popCnnModel, 'Value');
        key        = cnnModelKeys{modelIdx};
        modelNames = get(popCnnModel, 'String');
        modelLabel = modelNames{modelIdx};

        showEvalView(false);
        set(fig, 'Pointer', 'watch');
        try
            ensureModelLoaded(key, modelLabel);

            set(txtCnnInfo, 'String', sprintf('Menjalankan inferensi %s...', modelLabel));
            drawnow;
            tStart = tic;
            [~, predIdx] = predict_semantic(appData.imgOrig, appData.nets.(key));
            elapsed = toc(tStart);

            appData.predIdx        = predIdx;
            appData.predModelLabel = modelLabel;
            set(tblMetrics, 'Data', semanticMetrics(modelLabel, elapsed));
            set(txtCnnInfo, 'String', sprintf('Selesai: %s (%.2f detik).', modelLabel, elapsed));
            updateVisuals(false);
        catch ME
            set(txtCnnInfo, 'String', 'Gagal menjalankan segmentasi semantik.');
            errordlg(['Gagal menjalankan Deep Learning: ', ME.message], 'Error Proses');
        end
        set(fig, 'Pointer', 'arrow');
    end

    % Muat model hanya sekali, lalu simpan di appData untuk pemanggilan berikutnya
    function ensureModelLoaded(key, modelLabel)
        if ~isempty(appData.nets.(key)), return; end

        set(txtCnnInfo, 'String', sprintf('Memuat model %s dari file ONNX, mohon tunggu...', modelLabel));
        wbLoad = waitbar(0, sprintf('Memuat model %s dari file ONNX...\n(sekitar 20 detik, hanya sekali per sesi)', modelLabel), ...
                         'Name', 'Memuat Model CNN');
        closeLoad = onCleanup(@() deleteIfValid(wbLoad));
        drawnow;

        loaded = setup_onnx_model([], {key});
        if isempty(loaded.(key))
            error('File ONNX untuk %s tidak ditemukan di folder src/models.', modelLabel);
        end
        appData.nets.(key) = loaded.(key);
        waitbar(1, wbLoad, sprintf('Model %s berhasil dimuat.', modelLabel));
    end

    % --- EVALUASI MODEL PADA BANYAK CITRA (TEST SET / SELURUH DATASET) ---
    function evaluateDataset()
        modelIdx   = get(popCnnModel, 'Value');
        key        = cnnModelKeys{modelIdx};
        modelNames = get(popCnnModel, 'String');
        modelLabel = modelNames{modelIdx};
        scopeNames = get(popEvalScope, 'String');
        scopeLabel = scopeNames{get(popEvalScope, 'Value')};
        evalFiles  = listCamvidImages(get(popEvalScope, 'Value') == 1);
        numImgs    = numel(evalFiles);
        numCls     = numel(classNames);

        if numImgs == 0
            errordlg('Tidak ada citra CamVid yang ditemukan untuk dievaluasi.', 'Error Evaluasi');
            return;
        end

        showEvalView(false);   % pratinjau citra tampil selama evaluasi berjalan
        set(fig, 'Pointer', 'watch');
        set([btnEval, btnProcess, btnEvalView], 'Enable', 'off');
        restoreUi = onCleanup(@() restoreAfterEval());

        try
            ensureModelLoaded(key, modelLabel);
        catch ME
            errordlg(['Gagal memuat model: ', ME.message], 'Error Evaluasi');
            return;
        end

        % Progress bar dengan tombol batal; hasil parsial tetap dihitung jika dibatalkan
        wbEval = waitbar(0, sprintf('Menyiapkan evaluasi %d citra...', numImgs), ...
                         'Name', ['Evaluasi ', modelLabel], ...
                         'CreateCancelBtn', 'setappdata(gcbf, ''cancel'', true)');
        setappdata(wbEval, 'cancel', false);
        set(findall(wbEval, 'Type', 'text'), 'Interpreter', 'none');   % nama file mengandung '_'
        closeEval = onCleanup(@() deleteIfValid(wbEval));

        confMat   = zeros(numCls);   % baris = ground truth, kolom = prediksi
        numDone   = 0;
        inferTime = 0;
        cancelled = false;
        tStart    = tic;

        try
            for iImg = 1:numImgs
                if ~isvalid(wbEval) || getappdata(wbEval, 'cancel')
                    cancelled = true;
                    break;
                end

                fileName = evalFiles{iImg};
                [~, stem] = fileparts(fileName);
                lblPath = fullfile(pathCamVidLabel, [stem '_L.png']);
                if ~isfile(lblPath), continue; end

                img = imread(fullfile(pathCamVid, fileName));
                [gtIdx, gtRgb] = rgb_to_camvid11(imread(lblPath));

                tInfer = tic;
                [~, predIdx] = predict_semantic(img, appData.nets.(key));
                inferTime = inferTime + toc(tInfer);

                % Akumulasi confusion matrix (piksel Void diabaikan)
                valid = gtIdx >= 1;
                confMat = confMat + accumarray([double(gtIdx(valid)), double(predIdx(valid))], 1, [numCls, numCls]);
                numDone = numDone + 1;

                % Pratinjau langsung citra yang sedang diproses
                appData.imgOrig = img;  appData.imgSource = 'camvid';
                appData.gtIdx   = gtIdx; appData.gtRgb = gtRgb;
                appData.predIdx = predIdx; appData.predModelLabel = modelLabel;
                imshow(img, 'Parent', axOrig);
                title(axOrig, sprintf('Citra %d / %d', iImg, numImgs));
                updateVisuals(false);
                set(lblFileInfo, 'String', ['File: ', fileName]);
                set(lblDimInfo, 'String', sprintf('Dimensi: %d x %d px (RGB)', size(img, 1), size(img, 2)));

                % Perbarui progress bar beserta estimasi sisa waktu
                elapsed = toc(tStart);
                eta = elapsed / iImg * (numImgs - iImg);
                if isvalid(wbEval)
                    waitbar(iImg / numImgs, wbEval, sprintf('Memproses citra %d / %d (%.0f%%)\n%s  |  sisa waktu ~%s', ...
                            iImg, numImgs, 100 * iImg / numImgs, fileName, formatDuration(eta)));
                end
                set(txtCnnInfo, 'String', sprintf('Evaluasi %s: %d / %d citra diproses...', modelLabel, iImg, numImgs));
                drawnow limitrate;
            end
        catch ME
            errordlg(sprintf('Evaluasi berhenti di citra ke-%d: %s', numDone + 1, ME.message), 'Error Evaluasi');
        end

        if numDone == 0
            set(txtCnnInfo, 'String', 'Evaluasi dibatalkan sebelum ada citra yang diproses.');
            return;
        end

        % Metrik global dari confusion matrix gabungan (sama seperti eval.py)
        interPx = diag(confMat);
        unionPx = sum(confMat, 2) + sum(confMat, 1)' - interPx;
        iou = interPx ./ unionPx;          % NaN jika kelas tidak pernah muncul
        pixAcc = sum(interPx) / sum(confMat(:));
        mIoU = mean(iou, 'omitnan');
        totalTime = toc(tStart);

        statusStr = 'Selesai';
        if cancelled, statusStr = sprintf('Dibatalkan (hasil parsial %d / %d citra)', numDone, numImgs); end

        data = {'Model', modelLabel;
                'Data Evaluasi', scopeLabel;
                'Status', statusStr;
                'Jumlah Citra Diproses', sprintf('%d / %d', numDone, numImgs);
                'Total Waktu', formatDuration(totalTime);
                'Rata-rata Inferensi / Citra', sprintf('%.3f detik', inferTime / numDone);
                'Pixel Accuracy (global)', sprintf('%.2f %%', pixAcc * 100);
                'Mean IoU (mIoU)', sprintf('%.2f %%', mIoU * 100)};
        for iCls = 1:numCls
            data(end+1, :) = {['IoU ', classNames{iCls}], sprintf('%.2f %%', iou(iCls) * 100)}; %#ok<AGROW>
        end
        set(tblMetrics, 'Data', data);
        set(txtCnnInfo, 'String', sprintf('%s: %s pada %d citra | Pixel Acc %.2f%% | mIoU %.2f%%', ...
                                          statusStr, modelLabel, numDone, pixAcc * 100, mIoU * 100));

        % Simpan hasil agar bisa ditampilkan ulang lewat tombol, lalu tampilkan di jendela utama
        appData.lastEval = struct('modelLabel', modelLabel, 'scopeLabel', scopeLabel, 'statusStr', statusStr, ...
                                  'numDone', numDone, 'confMat', confMat, 'iou', iou, ...
                                  'pixAcc', pixAcc, 'mIoU', mIoU, 'tableData', {data});
        renderEvalView();
        set(btnEvalView, 'Visible', 'on');
        showEvalView(true);
    end

    function restoreAfterEval()
        set(fig, 'Pointer', 'arrow');
        set([btnEval, btnEvalView], 'Enable', 'on');
        if ~isempty(appData.imgOrig)
            set([btnProcess, btnReset], 'Enable', 'on');
        end
    end

    % Berpindah antara tampilan citra (false) dan tampilan hasil evaluasi keseluruhan (true)
    function showEvalView(showEval)
        if showEval && isempty(appData.lastEval), return; end
        if showEval
            set(pnlEvalView, 'Visible', 'on');
            set(btnEvalView, 'String', 'Tampilkan Citra');
            set(tblMetrics, 'Data', appData.lastEval.tableData);
        else
            set(pnlEvalView, 'Visible', 'off');
            set(btnEvalView, 'String', 'Tampilkan Hasil Evaluasi');
        end
    end

    % Gambar ringkasan evaluasi di panel kanan: grafik IoU per kelas + confusion matrix
    function renderEvalView()
        ev = appData.lastEval;
        delete(get(pnlEvalBar, 'Children'));
        delete(get(pnlEvalConf, 'Children'));

        set(lblEvalHeader, 'String', sprintf('Evaluasi %s | %s | %d citra | Pixel Accuracy %.2f%% | mIoU %.2f%%', ...
                                             ev.modelLabel, ev.scopeLabel, ev.numDone, ev.pixAcc * 100, ev.mIoU * 100));
        if ~strcmp(ev.statusStr, 'Selesai')
            set(lblEvalHeader, 'String', [get(lblEvalHeader, 'String'), '  -  ', ev.statusStr]);
        end

        axBar = axes('Parent', pnlEvalBar, 'Position', [0.25, 0.08, 0.66, 0.84]);
        iou = ev.iou;
        iouPct = iou * 100;
        iouPct(isnan(iouPct)) = 0;
        barh(axBar, iouPct, 'FaceColor', 'flat', 'CData', camvidCmap);
        set(axBar, 'YTick', 1:numel(classNames), 'YTickLabel', classNames, 'YDir', 'reverse');
        xlim(axBar, [0, 118]);   % ruang ekstra agar label nilai di ujung batang tidak terpotong
        xticks(axBar, 0:20:100);
        xlabel(axBar, 'IoU (%)');
        title(axBar, 'IoU per Kelas');
        grid(axBar, 'on');
        for iCls = 1:numel(classNames)
            text(axBar, iouPct(iCls) + 1, iCls, sprintf('%.1f', iouPct(iCls)), 'VerticalAlignment', 'middle');
        end

        axtoolbar(axBar, {'export', 'restoreview'});

        cm = confusionchart(pnlEvalConf, round(ev.confMat), classNames);
        sortClasses(cm, classNames);   % urutan kelas CamVid, bukan alfabetis
        cm.Normalization = 'row-normalized';
        cm.FontSize = 8;
        cm.Title = 'Confusion Matrix (dinormalisasi per baris Ground Truth)';
        cm.XLabel = 'Prediksi';
        cm.YLabel = 'Ground Truth';
    end

    function str = formatDuration(seconds)
        totalSec = round(seconds);
        if totalSec < 60
            str = sprintf('%d detik', totalSec);
        else
            str = sprintf('%d menit %02d detik', floor(totalSec / 60), mod(totalSec, 60));
        end
    end

    % waitbar dengan tombol batal harus di-delete (close() hanya memicu tombol batal)
    function deleteIfValid(h)
        if ~isempty(h) && isvalid(h)
            delete(h);
        end
    end

    % Metrik per citra terhadap ground truth (piksel Void diabaikan, sama seperti eval.py)
    function data = semanticMetrics(modelLabel, elapsed)
        data = {'Model', modelLabel;
                'Waktu Inferensi', sprintf('%.3f detik', elapsed)};

        if isempty(appData.gtIdx)
            data(end+1, :) = {'Ground Truth', 'Label tidak ditemukan'};
            return;
        end

        valid = appData.gtIdx >= 1;
        gt    = appData.gtIdx(valid);
        pred  = appData.predIdx(valid);

        % IoU hanya dihitung untuk kelas yang muncul di GT atau prediksi
        iou = nan(1, numel(classNames));
        for k = 1:numel(classNames)
            unionPx = nnz(gt == k | pred == k);
            if unionPx > 0
                iou(k) = nnz(gt == k & pred == k) / unionPx;
            end
        end

        data(end+1, :) = {'Pixel Accuracy (tanpa Void)', sprintf('%.2f %%', mean(pred == gt) * 100)};
        data(end+1, :) = {'Mean IoU (kelas yang muncul)', sprintf('%.2f %%', mean(iou, 'omitnan') * 100)};
        for k = 1:numel(classNames)
            if isnan(iou(k))
                iouStr = '- (tidak muncul)';
            else
                iouStr = sprintf('%.2f %%', iou(k) * 100);
            end
            data(end+1, :) = {['IoU ', classNames{k}], iouStr}; %#ok<AGROW>
        end
    end

    % --- FUNGSI EKSEKUSI OTOMATIS (EDGE DETECTION) ---
    function processEdgeDetectionAuto()
        if isempty(appData.imgOrig), return; end
        
        try
            opsList = get(popEdgeOp, 'String');
            methodEdge = lower(opsList{get(popEdgeOp, 'Value')});
            
            backendVariants = {'8-neighbor-neg', '4-neighbor-neg', '8-neighbor-pos', '4-neighbor-pos', 'custom'};
            variantStr = backendVariants{get(popVariant, 'Value')};
            
            threshList = get(popSegThresh, 'String');
            threshMethod = lower(threshList{get(popSegThresh, 'Value')});
            
            sigma = get(sldSigma, 'Value');
            segVal = round(get(sldSegVal, 'Value'));
            seRadius = round(get(sldSeRadius, 'Value'));
            minArea = round(get(sldMinArea, 'Value'));

            err = '';
            custom_H = [];
            
            % Ambil matriks jika mode custom dipilih
            if strcmp(variantStr, 'custom') && (strcmp(methodEdge, 'laplace') || strcmp(methodEdge, 'log'))
                custom_H = str2num(get(editCustomK, 'String')); %#ok<ST2NM>
                if isempty(custom_H)
                    error('Format Matriks Custom Salah! Gunakan format matriks MATLAB yang benar.');
                end
            end
            
            % 1. Eksekusi Operator Tepi
            if strcmp(methodEdge, 'laplace')
                [Jedge, err] = edge_detector(appData.imgOrig, methodEdge, variantStr, custom_H);
            elseif strcmp(methodEdge, 'log')
                [Jedge, err] = edge_detector(appData.imgOrig, methodEdge, sigma, variantStr, custom_H);
            elseif strcmp(methodEdge, 'canny')
                [Jedge, err] = edge_detector(appData.imgOrig, methodEdge, false, [], sigma);
            else
                [Jedge, err] = edge_detector(appData.imgOrig, methodEdge);
            end
            
            if ~isempty(err), error(err); end

            % 2. Eksekusi Masking & Segmentasi
            [segmented_img, binary_mask] = segment_object_edge(appData.imgOrig, Jedge, threshMethod, segVal, seRadius, minArea);
            
            appData.resEdgeMap  = Jedge;
            appData.resImgOut   = segmented_img;
            appData.resEdgeMask = binary_mask;
            
            totalPx = numel(binary_mask);
            objPx = sum(binary_mask(:));
            
            dataMetrik = {
                'Operator Tepi', upper(methodEdge);
                'Metode Thresholding', upper(threshMethod);
                'Luas Area Objek (px)', num2str(objPx);
                'Persentase Area', sprintf('%.2f %%', (objPx/totalPx)*100)
            };
            set(tblMetrics, 'Data', dataMetrik);
            updateVisuals(false);

        catch ME
            % Tampilkan Pop-up Error
            errordlg(ME.message, 'Error Parameter');
            
            % Jika error berkaitan dengan matriks/kernel, kembalikan ke default yang valid
            if contains(lower(ME.message), 'kernel') || contains(lower(ME.message), 'matriks')
                set(editCustomK, 'String', '[1 2 1; 2 -12 2; 1 2 1]');
            end
            
            % Reset kanvas visualisasi agar tidak menampilkan hasil lama
            resetCanvas();
        end
    end

    % --- FUNGSI MERENDER TAMPILAN ---
    function updateVisuals(~)
        valMethod = get(popMethod, 'Value');
        if valMethod == 3
            showSemanticResult();
            return;
        end
        if isempty(appData.resImgOut), return; end
        axis([axSplit axMerge], 'on');
        
        if valMethod == 1
            isPseudo = get(chkPseudo, 'Value');
            if isPseudo
                colorSplit = label2rgb(appData.resSplitMap, 'jet', 'k', 'shuffle');
                colorMerge = label2rgb(appData.resMergeMap, 'jet', 'k', 'shuffle');
                imshow(colorSplit, 'Parent', axSplit);
                imshow(colorMerge, 'Parent', axMerge);
            else
                imshow(appData.resSplitImg, 'Parent', axSplit);
                imshow(appData.resImgOut, 'Parent', axMerge);
            end
            title(axSplit, sprintf('Tahap Split (%d Blok)', appData.numBlocks));
            title(axMerge, sprintf('Tahap Merge (%d Region)', appData.numRegions));
            
        elseif valMethod == 2
            axis(axMask, 'on');
            imshow(appData.resEdgeMap,  'Parent', axSplit);
            imshow(appData.resEdgeMask, 'Parent', axMask);
            imshow(appData.resImgOut,   'Parent', axMerge);
            title(axSplit, 'Edge Map');
            title(axMask,  'Morph + Fill Holes');
            title(axMerge, 'Segmented Object');
            axtoolbar(axMask, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
        end
        axtoolbar(axSplit, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
        axtoolbar(axMerge, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
    end

    % Panel tengah = Ground Truth, panel kanan = prediksi CNN (warna atau overlay)
    function showSemanticResult()
        if isempty(appData.gtRgb)
            cla(axSplit); axis(axSplit, 'off');
            if isempty(appData.imgOrig)
                title(axSplit, 'Ground Truth (Menunggu)');
            else
                title(axSplit, 'Ground Truth (Label Tidak Ditemukan)');
            end
        else
            imshow(appData.gtRgb, 'Parent', axSplit);
            title(axSplit, 'Ground Truth (11 Kelas)');
            axtoolbar(axSplit, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
        end

        if isempty(appData.predIdx)
            cla(axMerge); axis(axMerge, 'off');
            title(axMerge, 'Prediksi CNN (Menunggu)');
        else
            if get(chkOverlay, 'Value')
                predImg = labeloverlay(appData.imgOrig, appData.predIdx, 'Colormap', camvidCmap, 'Transparency', 0.4);
            else
                predImg = label2rgb(appData.predIdx, camvidCmap);
            end
            imshow(predImg, 'Parent', axMerge);
            title(axMerge, ['Prediksi ', appData.predModelLabel]);
            axtoolbar(axMerge, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'}); 
        end
    end

    function resetCanvas()
        showEvalView(false);
        cla(axSplit, 'reset');
        cla(axMerge, 'reset');
        cla(axMask,  'reset');
        axis([axSplit axMerge axMask], 'off');

        appData.resImgOut   = [];
        appData.resEdgeMap  = [];
        appData.resEdgeMask = [];
        appData.predIdx     = [];
        set(tblMetrics, 'Data', cell(0,2));

        val = get(popMethod, 'Value');
        if val == 1
            title(axSplit, 'Tahap Split (Menunggu)');
            title(axMerge, 'Tahap Merge (Menunggu)');
            title(axMask, '');
        elseif val == 2
            title(axSplit, 'Edge Map (Menunggu)');
            title(axMask,  'Morph + Fill Holes (Menunggu)');
            title(axMerge, 'Segmented Object (Menunggu)');
            axtoolbar(axMask, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
        else
            title(axSplit, 'Ground Truth (Menunggu)');
            title(axMerge, 'Prediksi CNN (Menunggu)');
            title(axMask, '');
        end
        
        axtoolbar(axSplit, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
        axtoolbar(axMerge, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
    end

    function outImg = reconstructMeanImage(img, label_map)
        % Warnai tiap region dengan rata-rata pikselnya (accumarray: satu kali lintasan)
        img_dbl = double(img);
        outImg = zeros(size(img_dbl));
        labels = label_map(:);

        for c = 1:size(img, 3)
            ch_in = img_dbl(:,:,c);
            region_mean = accumarray(labels, ch_in(:), [], @mean);
            outImg(:,:,c) = reshape(region_mean(labels), size(label_map));
        end
        if isinteger(img)
            outImg = uint8(outImg);
        end
    end
end