function nets = setup_onnx_model(models_dir)
    % SETUP_ONNX_MODEL Memuat model ONNX U-Net++ dan DeepLabV3+ sebagai dlnetwork.
    if nargin < 1
        base_dir = fileparts(mfilename('fullpath'));
        models_dir = fullfile(base_dir, '..', '..', 'models');
    end

    nets = struct('unetpp', [], 'deeplab', []);
    files = struct( ...
        'unetpp',  fullfile(models_dir, 'camvid_unetpp_resnet34.onnx'), ...
        'deeplab', fullfile(models_dir, 'camvid_deeplab_resnet34.onnx') ...
    );

    keys = fieldnames(files);
    for i = 1:numel(keys)
        key = keys{i};
        fpath = files.(key);
        if isfile(fpath)
            try
                % MATLAB R2023b atau lebih baru
                nets.(key) = importNetworkFromONNX(fpath);
            catch
                % Fallback untuk MATLAB R2020b - R2023a agar tetap menghasilkan dlnetwork
                nets.(key) = importONNXNetwork(fpath, 'TargetNetwork', 'dlnetwork');
            end
            fprintf('[OK] Berhasil memuat model %s\n', key);
        else
            warning('File model tidak ditemukan: %s', fpath);
        end
    end
end