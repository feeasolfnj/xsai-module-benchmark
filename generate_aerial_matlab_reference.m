function generate_aerial_matlab_reference(model_dir, input_path, output_dir)
% Adapter only: execute the unchanged NVIDIA Aerial 5GModel functions
% used by genPdsch.m, up to (but excluding) scrambling/modulation.
% Works with MATLAB or GNU Octave for these standalone arithmetic functions.
    pxsch = fullfile(model_dir, 'pxsch');
    shared = fullfile(model_dir, 'shared');
    addpath(pxsch, '-begin');
    addpath(shared, '-begin');
    checks = {'add_CRC_LUT', shared; 'code_block_segment', pxsch; ...
              'LDPC_encode', pxsch; 'load_Tanner', pxsch; ...
              'compute_core_pairity', pxsch; 'compute_ext_pairity', pxsch; ...
              'compute_check', pxsch; 'rate_match', pxsch};
    for k = 1:size(checks,1)
        assert(strcmp(which(checks{k,1}), fullfile(checks{k,2}, [checks{k,1} '.m'])), ...
               ['Unexpected function resolution: ' checks{k,1}]);
    end

    % Assemble only the official table fields needed here, as loadTable.m does.
    bg = load(fullfile(pxsch, 'Tanner_BG1.mat'));
    crc = load(fullfile(pxsch, 'crcTable.mat'));
    table.BG1_NeighborIndicies = bg.NeighborIndicies;
    table.BG1_numNeighbors = bg.numNeighbors;
    for k = 1:8
        name = sprintf('NeighborPermutations_LS%d', k);
        table.(['BG1_' name]) = bg.(name);
    end
    table.crcTable_24A = crc.crcTable_24A;
    table.crcTable_24B = crc.crcTable_24B;

    fid = fopen(input_path, 'rb');
    assert(fid >= 0, 'Cannot open TB payload');
    raw = fread(fid, Inf, '*uint8');
    fclose(fid);
    assert(numel(raw) == 1185, 'Unexpected TB byte count');
    % The input file stores the first TB bit at the MSB of each byte.
    tb = zeros(9480,1);
    for k = 1:8
        tb(k:8:end) = bitget(raw, 9-k);
    end

    % Same coding parameters and function sequence as genPdsch.m.
    C=2; K=4928; F=152; K_prime=4776; BGN=1; Zc=224; i_LS=4;
    qam=2; nl=1; G=14400; N_data_used=G/(qam*nl); rvIdx=0; Nref=138318;
    tb_crc = add_CRC_LUT(tb, '24A', table);
    cb = code_block_segment(tb_crc, C, K, F, K_prime, table);
    [encoded, clean] = LDPC_encode(cb, C, K, F, BGN, i_LS, Zc, table);
    final = rate_match(encoded, C, qam, nl, N_data_used, rvIdx, BGN, Zc, Nref, G);
    assert(numel(tb_crc) == 9504 && isequal(size(cb),[4928 2]), 'Unexpected pre-LDPC shape');
    assert(isequal(size(clean),[15232 2]) && numel(final) == G, 'Unexpected output shape');
    cb(cb == -1) = 0;
    write_bits(fullfile(output_dir,'tb_crc.bits'), tb_crc);
    write_bits(fullfile(output_dir,'cb.bits'), cb);
    write_bits(fullfile(output_dir,'ldpc.bits'), clean(2*Zc+1:end,:));
    write_bits(fullfile(output_dir,'final.bits'), final);
    fid=fopen(fullfile(output_dir,'engine-version.txt'),'wt');
    assert(fid>=0,'Cannot record reference engine');
    fprintf(fid,'%s\n',version());
    fclose(fid);
end

function write_bits(path, bits)
    assert(all(bits(:)==0 | bits(:)==1), 'Non-binary reference output');
    fid=fopen(path,'wb');
    assert(fid>=0,'Cannot open output file');
    n=fwrite(fid,uint8(bits(:)),'uint8');
    fclose(fid);
    assert(n==numel(bits),'Incomplete reference output');
end
