function delta = transformer_ileri(p,X)
% X: N x 48; each row is [power1 wind1 ... power24 wind24], standardized.
% delta: 6 x N normalized increments. Only the final query is required.
n=size(X,1);
assert(size(X,2)==48,'Expected 24 interleaved power and wind-speed pairs.');
history=reshape(X.',2,24,n);
embedded=reshape(p.embedW*reshape(history,2,[])+p.embedB,16,24,n)+p.pos;
qkv=reshape(p.qkvW*reshape(embedded,16,[])+p.qkvB,48,24,n);
heads=cell(1,2);
for head=1:2
    rows=(head-1)*8+(1:8);
    query=qkv(rows,24,:);
    keys=qkv(16+rows,:,:);
    values=qkv(32+rows,:,:);
    logits=sum(query.*keys,1)./sqrt(8);
    weights=exp(logits-max(logits,[],2));
    weights=weights./sum(weights,2);
    heads{head}=reshape(sum(weights.*values,2),8,n);
end
last=reshape(embedded(:,24,:),16,n);
attention=p.outW*vertcat(heads{:})+p.outB;
state=normalizeChannels(last+attention,p.norm1W,p.norm1B);
feed=p.ff2W*max(0,p.ff1W*state+p.ff1B)+p.ff2B;
state=normalizeChannels(state+feed,p.norm2W,p.norm2B);
delta=p.readW*state+p.readB;
end

function y=normalizeChannels(x,gain,bias)
centered=x-mean(x,1);
y=gain.*centered./sqrt(mean(centered.^2,1)+1e-5)+bias;
end
