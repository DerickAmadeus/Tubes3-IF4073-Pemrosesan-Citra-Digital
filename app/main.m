function main()
    % =========================================================================
    % INISIALISASI PATH & STATE APLIKASI
    % =========================================================================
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

    pathBSDS   = fullfile(root_dir, 'datasets', 'BSDS500_Tugas3_Test_8', 'bsds500_test_8');
    pathCamVid = fullfile(root_dir, 'datasets', 'CamVid', 'CamVid_RGB');

    % =========================================================================
    % PEMBUATAN JENDELA UTAMA
    % =========================================================================
    fig = figure('Name', 'Tugas Segmentasi Citra & Deep Learning (CNN)', ...
                 'NumberTitle', 'off', 'MenuBar', 'none', 'Resize', 'off', ...
                 'Position', [50, 50, 1320, 680]);

    % -------------------------------------------------------------------------
    % PANEL KIRI: KONTROL & ANALISIS (Lebar 480)
    % -------------------------------------------------------------------------
    pnlLeft = uipanel('Parent', fig, 'Title', 'Panel Kontrol', ...
                      'FontWeight', 'bold', 'Units', 'pixels', 'Position', [10, 10, 480, 660]);

    pnlMeth = uipanel('Parent', pnlLeft, 'Title', '1. Metode Segmentasi', ...
                     'FontWeight', 'bold', 'Units', 'pixels', 'Position', [10, 580, 458, 60]);
    metodeList = {'Split and Merge (BSDS500)', 'Edge Detection (BSDS500)', 'Deep Learning CNN (CamVid)'};
    popMethod = uicontrol('Parent', pnlMeth, 'Style', 'popupmenu', ...
                          'String', metodeList, 'Value', 1, ...
                          'Position', [10, 10, 430, 25], 'Callback', @methodChanged);

    pnlImg = uipanel('Parent', pnlLeft, 'Title', '2. Input Citra Uji', ...
                     'FontWeight', 'bold', 'Units', 'pixels', 'Position', [10, 500, 458, 70]);
    uicontrol('Parent', pnlImg, 'Style', 'text', 'String', 'File:', ...
              'HorizontalAlignment', 'left', 'Position', [10, 18, 40, 20]);
    popFile = uicontrol('Parent', pnlImg, 'Style', 'popupmenu', 'String', {'-'}, ...
                        'Position', [50, 15, 290, 25]);
    uicontrol('Parent', pnlImg, 'Style', 'pushbutton', 'String', 'Muat Citra', ...
              'FontWeight', 'bold', 'Position', [350, 15, 95, 25], 'Callback', @(~,~) loadImage());

    % 3. Parameter Konfigurasi (Dinamis)
    pnlParams = uipanel('Parent', pnlLeft, 'Title', '3. Parameter Konfigurasi', ...
                        'FontWeight', 'bold', 'Units', 'pixels', 'Position', [10, 310, 458, 180]);
    
    % --- KELOMPOK INPUT: SPLIT AND MERGE (Hybrid Input) ---
    txtThresh = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Threshold Std. Deviasi:', 'HorizontalAlignment', 'left', 'Position', [10, 135, 130, 20]);
    sldThresh = uicontrol('Parent', pnlParams, 'Style', 'slider', 'Min', 1, 'Max', 128, 'Value', 15, 'SliderStep', [1/127, 10/127], 'Position', [150, 135, 250, 20], 'Callback', @smSliderUpdate);
    editThreshVal = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '15', 'Position', [410, 135, 35, 22], 'Callback', @smTextUpdate);
    
    txtMinDim = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Min Dimensi Blok:', 'HorizontalAlignment', 'left', 'Position', [10, 105, 130, 20]);
    sldMinDim = uicontrol('Parent', pnlParams, 'Style', 'slider', 'Min', 2, 'Max', 128, 'Value', 4, 'SliderStep', [1/126, 10/126], 'Position', [150, 105, 250, 20], 'Callback', @smSliderUpdate);
    editMinDimVal = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '4', 'Position', [410, 105, 35, 22], 'Callback', @smTextUpdate);
    
    chkPseudo = uicontrol('Parent', pnlParams, 'Style', 'checkbox', 'String', 'Gunakan Mode Warna Acak (Pseudo-Color)', ...
                          'Position', [10, 50, 300, 20], 'Callback', @(~,~) updateVisuals(true));
                          
    groupSplitMerge = [txtThresh, sldThresh, editThreshVal, txtMinDim, sldMinDim, editMinDimVal, chkPseudo];

    % --- KELOMPOK INPUT: EDGE DETECTION (Hybrid Input) ---
    txtOp = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Operator:', 'HorizontalAlignment', 'left', 'Position', [10, 135, 60, 20]);
    popEdgeOp = uicontrol('Parent', pnlParams, 'Style', 'popupmenu', 'String', {'Sobel', 'Prewitt', 'Roberts', 'Laplace', 'LoG', 'Canny'}, 'Position', [80, 135, 100, 22], 'Callback', @edgeOpChanged);
    
    txtSigma = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Sigma:', 'HorizontalAlignment', 'left', 'Position', [190, 135, 40, 20], 'Visible', 'off');
    sldSigma = uicontrol('Parent', pnlParams, 'Style', 'slider', 'Min', 0.1, 'Max', 10, 'Value', 1.4, 'Position', [240, 135, 150, 20], 'Visible', 'off', 'Callback', @edgeInputChanged);
    editSigmaVal = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '1.4', 'Position', [400, 135, 35, 22], 'Visible', 'off', 'Callback', @edgeTextUpdate);
    
    txtVariant = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Laplace Var:', 'HorizontalAlignment', 'left', 'Position', [10, 105, 70, 20], 'Visible', 'off');
    matrixList = {'[1 1 1; 1 -8 1; 1 1 1]', '[0 1 0; 1 -4 1; 0 1 0]', '[-1 -1 -1; -1 8 -1; -1 -1 -1]', '[0 -1 0; -1 4 -1; 0 -1 0]', 'Custom Kernel...'};
    popVariant = uicontrol('Parent', pnlParams, 'Style', 'popupmenu', 'String', matrixList, 'Position', [80, 105, 170, 22], 'Visible', 'off', 'Callback', @variantChanged);
    
    txtCustomK = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Input Matriks:', 'HorizontalAlignment', 'left', 'Position', [260, 105, 75, 20], 'Visible', 'off');
    editCustomK = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '[1 2 1; 2 -12 2; 1 2 1]', 'Position', [340, 105, 100, 22], 'Visible', 'off', 'Callback', @edgeInputChanged);    
    
    txtSegThresh = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Metode Biner:', 'HorizontalAlignment', 'left', 'Position', [10, 75, 80, 20]);
    % Opsi 'Auto' telah dihapus
    popSegThresh = uicontrol('Parent', pnlParams, 'Style', 'popupmenu', 'String', {'Otsu', 'Percentile', 'Manual'}, 'Position', [90, 75, 90, 22], 'Callback', @edgeSegThreshChanged);
    
    txtSegVal = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Nilai (0-100):', 'HorizontalAlignment', 'left', 'Position', [190, 75, 80, 20], 'Visible', 'off');
    sldSegVal = uicontrol('Parent', pnlParams, 'Style', 'slider', 'Min', 0, 'Max', 100, 'Value', 90, 'SliderStep', [1/100, 10/100], 'Position', [270, 75, 120, 20], 'Visible', 'off', 'Callback', @edgeInputChanged);
    editSegVal = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '90', 'Position', [400, 75, 35, 22], 'Visible', 'off', 'Callback', @edgeTextUpdate);
    
    txtSeRadius = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Radius Morph:', 'HorizontalAlignment', 'left', 'Position', [10, 45, 80, 20]);
    sldSeRadius = uicontrol('Parent', pnlParams, 'Style', 'slider', 'Min', 1, 'Max', 20, 'Value', 3, 'SliderStep', [1/19, 5/19], 'Position', [90, 45, 80, 20], 'Callback', @edgeInputChanged);
    editSeRadius = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '3', 'Position', [180, 45, 35, 22], 'Callback', @edgeTextUpdate);
    
    txtMinArea = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', 'Min Area (px):', 'HorizontalAlignment', 'left', 'Position', [225, 45, 80, 20]);
    sldMinArea = uicontrol('Parent', pnlParams, 'Style', 'slider', 'Min', 0, 'Max', 5000, 'Value', 500, 'SliderStep', [50/5000, 500/5000], 'Position', [305, 45, 90, 20], 'Callback', @edgeInputChanged);
    editMinArea = uicontrol('Parent', pnlParams, 'Style', 'edit', 'String', '500', 'Position', [405, 45, 40, 22], 'Callback', @edgeTextUpdate);
    
    groupEdge = [txtOp, popEdgeOp, txtSigma, sldSigma, editSigmaVal, txtVariant, popVariant, txtCustomK, editCustomK, ...
                 txtSegThresh, popSegThresh, txtSegVal, sldSegVal, editSegVal, txtSeRadius, sldSeRadius, editSeRadius, txtMinArea, sldMinArea, editMinArea];

    % --- KELOMPOK INPUT: PLACEHOLDER CNN ---
    txtCNN = uicontrol('Parent', pnlParams, 'Style', 'text', 'String', '[Slot Integrasi Modul Deep Learning Sedang Disiapkan]', 'HorizontalAlignment', 'center', 'Position', [10, 70, 438, 20]);
    groupCNN = [txtCNN];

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
    pnlRight = uipanel('Parent', fig, 'Title', 'Visualisasi Hasil Segmentasi (Gunakan ikon "..." untuk Export Gambar)', ...
                       'FontWeight', 'bold', 'Units', 'pixels', 'Position', [500, 10, 810, 660]);

    axOrig  = axes('Parent', pnlRight, 'Position', [0.03, 0.35, 0.29, 0.45]);
    axSplit = axes('Parent', pnlRight, 'Position', [0.35, 0.35, 0.29, 0.45]);
    axMerge = axes('Parent', pnlRight, 'Position', [0.68, 0.35, 0.29, 0.45]);
    
    axis([axOrig axSplit axMerge], 'off');
    title(axOrig, 'Citra Asli');
    title(axSplit, 'Tahap 1 (Menunggu)');
    title(axMerge, 'Tahap 2 (Menunggu)');

    axtoolbar(axOrig, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
    axtoolbar(axSplit, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
    axtoolbar(axMerge, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});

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

    % --- Transisi Modul Utama ---
    function methodChanged(~, ~)
        val = get(popMethod, 'Value');
        refreshDirectories();
        
        set(groupSplitMerge, 'Visible', 'off');
        set(groupEdge, 'Visible', 'off');
        set(groupCNN, 'Visible', 'off');
        
        if val == 1
            set(groupSplitMerge, 'Visible', 'on');
            set(btnProcess, 'Visible', 'on'); 
            title(axSplit, 'Tahap Split (Menunggu)');
            title(axMerge, 'Tahap Merge (Menunggu)');
            resetCanvas();
            
        elseif val == 2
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
            set(groupCNN, 'Visible', 'on');
            set(btnProcess, 'Visible', 'on');
            title(axSplit, 'Ground Truth (Menunggu)');
            title(axMerge, 'CNN Prediction (Menunggu)');
            resetCanvas();
        end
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
        
        f = dir(fullfile(targetDir, '*.jpg'));
        fNames = {f(~[f.isdir]).name}';
        fNames = fNames(~startsWith(fNames, '.'));
        
        if isempty(fNames)
            fNames = {'(Tidak ada file .jpg)'};
        end
        set(popFile, 'String', fNames, 'Value', 1);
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
            
            set([btnProcess, btnReset], 'Enable', 'on');
            
            if val == 2
                processEdgeDetectionAuto();
            end
        catch ME
            errordlg(['Gagal memuat citra: ', ME.message], 'Error IO');
        end
    end

    % --- FUNGSI EKSEKUSI MANUAL (SPLIT AND MERGE) ---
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
                [Jedge, err] = edge_detector(appData.imgOrig, methodEdge, true, [], sigma);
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
                'Metode Binarisasi', upper(threshMethod);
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
        if isempty(appData.resImgOut), return; end
        valMethod = get(popMethod, 'Value');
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
            imshow(appData.resEdgeMap, 'Parent', axSplit);
            imshow(appData.resImgOut, 'Parent', axMerge);
            title(axSplit, 'Edge Map');
            title(axMerge, 'Segmented Object');
        end
    end

    function resetCanvas()
        cla(axSplit, 'reset');
        cla(axMerge, 'reset');
        axis([axSplit axMerge], 'off');
        
        appData.resImgOut = [];
        set(tblMetrics, 'Data', cell(0,2));
        
        val = get(popMethod, 'Value');
        if val == 1
            title(axSplit, 'Tahap Split (Menunggu)');
            title(axMerge, 'Tahap Merge (Menunggu)');
        elseif val == 2
            title(axSplit, 'Edge Map (Menunggu)');
            title(axMerge, 'Segmented Object (Menunggu)');
        end
        
        axtoolbar(axSplit, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
        axtoolbar(axMerge, {'export', 'pan', 'zoomin', 'zoomout', 'restoreview'});
    end

    function outImg = reconstructMeanImage(img, label_map)
        img_dbl = double(img);
        outImg = zeros(size(img_dbl));
        num_labels = max(label_map(:));
        
        if size(img, 3) == 3
            for c = 1:3
                ch_in = img_dbl(:,:,c);
                ch_out = zeros(size(ch_in));
                for k = 1:num_labels
                    mask = (label_map == k);
                    if any(mask(:))
                        ch_out(mask) = mean(ch_in(mask));
                    end
                end
                outImg(:,:,c) = ch_out;
            end
        else
            for k = 1:num_labels
                mask = (label_map == k);
                if any(mask(:))
                    outImg(mask) = mean(img_dbl(mask));
                end
            end
        end
        if isinteger(img)
            outImg = uint8(outImg);
        end
    end
end