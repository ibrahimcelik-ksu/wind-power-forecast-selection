function [val,tah] = transformer_egit(X,Y,temel,egitim,dog,test,ad)
% Train three independent encoders and select each epoch on validation only.
assert(ismember(ad,["Transformer-MAE","Transformer-MSE"]));
X=single(X); Y=single(Y);
val=zeros(numel(dog),6); tah=zeros(numel(test),6);
lossMAE=(ad=="Transformer-MAE");
for seed=[17 41 73]
    rng(seed,'twister');
    p=baslat(); avg=[]; avgSq=[]; iter=0; best=Inf;
    rng(43,'twister');
    for epoch=1:10
        order=egitim(randperm(numel(egitim)));
        for j=1:192:numel(order)
            ids=order(j:min(j+191,end)); iter=iter+1;
            g=dlfeval(@gradientForBatch,p,X(ids,:),Y(ids,:),lossMAE);
            [p,avg,avgSq]=adamupdate(p,g,avg,avgSq,iter,0.002,0.9,0.999);
        end
        err=increments(p,X(dog,:))-Y(dog,:);
        if lossMAE, score=mean(abs(err),'all'); else, score=mean(err.^2,'all'); end
        assert(isfinite(score),'Non-finite validation loss.');
        if score<best, best=score; chosen=p; end
    end
    val=val+bounded(chosen,X(dog,:),temel(dog))/3;
    tah=tah+bounded(chosen,X(test,:),temel(test))/3;
end
end

function p=baslat()
sizes=[2 16;16 48;16 16;16 32;32 16;16 6];
names={'embed','qkv','out','ff1','ff2','read'};
for k=1:numel(names)
    a=sizes(k,1); b=sizes(k,2); radius=sqrt(6/(a+b));
    p.([names{k} 'W'])=dlarray((2*rand(b,a,'single')-1)*radius);
    p.([names{k} 'B'])=dlarray(zeros(b,1,'single'));
end
p.pos=dlarray(.02*randn(16,24,'single'));
p.norm1W=dlarray(ones(16,1,'single')); p.norm1B=dlarray(zeros(16,1,'single'));
p.norm2W=dlarray(ones(16,1,'single')); p.norm2B=dlarray(zeros(16,1,'single'));
end

function g=gradientForBatch(p,x,y,lossMAE)
e=transformer_ileri(p,x)-y.';
if lossMAE, L=mean(abs(e),'all'); else, L=mean(e.^2,'all'); end
g=dlgradient(L,p);
end

function result=increments(p,x)
result=zeros(size(x,1),6,'single');
for j=1:512:size(x,1)
    ids=j:min(j+511,size(x,1));
    result(ids,:)=extractdata(transformer_ileri(p,x(ids,:))).';
end
end

function f=bounded(p,x,base)
f=max(0,min(1.05,base(:)+double(increments(p,x))));
end
