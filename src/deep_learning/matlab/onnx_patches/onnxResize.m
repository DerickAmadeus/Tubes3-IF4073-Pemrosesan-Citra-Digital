function [Y, numDimsY] = onnxResize(X, ONNXRoi, ONNXScales, numDimsX, ~, ~, ...
                                    coordinate_transformation_mode, ~, mode, nearest_mode, varargin)
% ONNXRESIZE Implementasi operator ONNX Resize (opset 11) untuk model hasil importNetworkFromONNX.
%
% File ini BUKAN dipanggil langsung. setup_onnx_model.m menyalinnya ke
% +<nama_model>/+ops/onnxResize.m setelah impor, menggantikan placeholder kosong
% yang dibuat importer.
%
% Alasan: DeepLabV3+ memakai nn.Upsample(mode='bilinear', align_corners=True), yang
% diekspor sebagai Resize dengan coordinate_transformation_mode = "align_corners".
% dlresize bawaan MATLAB tidak mendukung mode ini, sehingga importer hanya membuat
% placeholder. Di sini mode tersebut diimplementasikan sebagai interpolasi bilinear
% separabel: Y = A_w * X * A_h', dengan A matriks interpolasi linear align_corners.
%
% X berada dalam urutan dimensi reverse-ONNX: [W H C N].

    numDimsY = numDimsX;
    if isdlarray(ONNXScales), ONNXScales = extractdata(ONNXScales); end

    if string(coordinate_transformation_mode) == "align_corners" && string(mode) == "linear"
        scales = flip(double(ONNXScales(:)'));      % urutan [W H C N]
        inW = size(X, 1);
        inH = size(X, 2);
        Aw = interpMatrix(inW, floor(inW * scales(1)), X);
        Ah = interpMatrix(inH, floor(inH * scales(2)), X);
        Y = pagemtimes(pagemtimes(Aw, X), Ah.');   % [outW outH C N]
    else
        % Mode lain diteruskan ke dlresize, sama seperti kode bawaan importer
        prepFcn = str2func([packageName() '.ops.prepareResize11Args']);
        [S, Z, fmt, M, G, R] = prepFcn(ONNXRoi, ONNXScales, [], ...
            coordinate_transformation_mode, mode, nearest_mode, numDimsX);
        if isempty(S)
            Y = dlresize(X, 'OutputSize', Z, 'DataFormat', fmt, 'Method', M, ...
                'GeometricTransformMode', G, 'NearestRoundingMode', R);
        else
            Y = dlresize(X, 'Scale', S, 'DataFormat', fmt, 'Method', M, ...
                'GeometricTransformMode', G, 'NearestRoundingMode', R);
        end
    end
end

function A = interpMatrix(nIn, nOut, proto)
% Matriks interpolasi linear align_corners berukuran nOut x nIn:
% piksel output ke-i diambil dari posisi sumber i*(nIn-1)/(nOut-1).
    if nOut > 1
        src = (0:nOut-1)' * (nIn - 1) / (nOut - 1);
    else
        src = 0;
    end
    i0 = min(floor(src), nIn - 1);
    i1 = min(i0 + 1, nIn - 1);
    w1 = src - i0;
    r  = (1:nOut)';
    A  = accumarray([r, i0 + 1], 1 - w1, [nOut, nIn]) + accumarray([r, i1 + 1], w1, [nOut, nIn]);

    if isdlarray(proto), proto = extractdata(proto(1)); else, proto = proto(1); end
    A = cast(A, 'like', proto);
end

function name = packageName()
% Nama package diambil dari lokasi file: .../+<nama_model>/+ops/onnxResize.m
    [~, pkgDir] = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    name = pkgDir(2:end);
end
