// Exact double-precision triangle BVH. No skin or bone approximation.
// Build once per immutable posed skin; nearest point and oriented crossings.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
#include <limits>
#include <new>
#ifdef _OPENMP
#include <omp.h>
#endif
struct V {
    double x,y,z;
    V operator+(V b) const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double s) const{return {x*s,y*s,z*s};}
    double operator[](int i) const{return i==0?x:i==1?y:z;}
};
static double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static double norm2(V a){return dot(a,a);}
static V readv(const double* p){return {p[0],p[1],p[2]};}
static V segment(V p,V a,V b){V v=b-a;return a+v*std::clamp(dot(p-a,v)/std::max(norm2(v),1e-30),0.,1.);}
struct Tri {V a,b,c,lo,hi,center;int64_t vertex[3];};
struct Node {V lo,hi;int start,count,left=-1,right=-1;};
static V closest(V p,const Tri& t){
    V a=t.a,b=t.b,c=t.c,ab=b-a,ac=c-a,ap=p-a;
    if(norm2(cross(ab,ac))<1e-28){
        V q=segment(p,a,b),r=segment(p,a,c),s=segment(p,b,c);
        if(norm2(p-r)<norm2(p-q))q=r;
        if(norm2(p-s)<norm2(p-q))q=s;
        return q;
    }
    double d1=dot(ab,ap),d2=dot(ac,ap);
    if(d1<1e-13 && d2<1e-13)return a;
    V bp=p-b;double d3=dot(ab,bp),d4=dot(ac,bp);
    if(d3>-1e-13 && d4<=d3)return b;
    double vc=d1*d4-d3*d2;
    if(vc<1e-13 && d1>-1e-13 && d3<1e-13)return a+ab*(d1/(d1-d3));
    V cp=p-c;double d5=dot(ab,cp),d6=dot(ac,cp);
    if(d6>-1e-13 && d5<=d6)return c;
    double vb=d5*d2-d1*d6;
    if(vb<1e-13 && d2>-1e-13 && d6<1e-13)return a+ac*(d2/(d2-d6));
    double va=d3*d6-d5*d4;
    if(va<1e-13 && d4-d3>-1e-13 && d5-d6>-1e-13)return b+(c-b)*((d4-d3)/((d4-d3)+(d5-d6)));
    double denom=1./(va+vb+vc);return a+ab*(vb*denom)+ac*(vc*denom);
}
static double boxdist(V p,const Node& n){
    double d=0;for(int i=0;i<3;i++){double x=std::max({n.lo[i]-p[i],0.,p[i]-n.hi[i]});d+=x*x;}return d;
}
static bool raybox(V p,V d,const Node& n){
    double near=0,far=std::numeric_limits<double>::infinity();
    for(int i=0;i<3;i++){
        double a=(n.lo[i]-p[i])/d[i],b=(n.hi[i]-p[i])/d[i];
        if(a>b)std::swap(a,b);near=std::max(near,a-1e-12);far=std::min(far,b+1e-12);
    }return far>=near;
}
struct Hit{double t;int sign;int face;};
class Tree {
public:
    std::vector<Tri> triangles;std::vector<int> order;std::vector<Node> nodes;
    Tree(const double* v,const int64_t* f,int64_t nf){
        triangles.reserve(nf);order.resize(nf);std::iota(order.begin(),order.end(),0);nodes.reserve(2*nf);
        for(int64_t i=0;i<nf;i++){
            V a=readv(v+3*f[3*i]),b=readv(v+3*f[3*i+1]),c=readv(v+3*f[3*i+2]);
            V lo{std::min({a.x,b.x,c.x}),std::min({a.y,b.y,c.y}),std::min({a.z,b.z,c.z})};
            V hi{std::max({a.x,b.x,c.x}),std::max({a.y,b.y,c.y}),std::max({a.z,b.z,c.z})};
            triangles.push_back({a,b,c,lo,hi,(a+b+c)*(1./3.),{f[3*i],f[3*i+1],f[3*i+2]}});
        }build(0,(int)nf);
    }
    int build(int start,int count){
        double inf=std::numeric_limits<double>::infinity();V lo{inf,inf,inf},hi{-inf,-inf,-inf};
        for(int i=start;i<start+count;i++){
            const Tri& t=triangles[order[i]];
            lo={std::min(lo.x,t.lo.x),std::min(lo.y,t.lo.y),std::min(lo.z,t.lo.z)};
            hi={std::max(hi.x,t.hi.x),std::max(hi.y,t.hi.y),std::max(hi.z,t.hi.z)};
        }
        int id=(int)nodes.size();nodes.push_back({lo,hi,start,count});
        if(count>8){
            V e=hi-lo;int axis=e.x>=e.y&&e.x>=e.z?0:e.y>=e.z?1:2;int mid=start+count/2;
            std::nth_element(order.begin()+start,order.begin()+mid,order.begin()+start+count,
                [&](int a,int b){return triangles[a].center[axis]<triangles[b].center[axis];});
            int left=build(start,mid-start),right=build(mid,start+count-mid);
            nodes[id].left=left;nodes[id].right=right;nodes[id].count=0;
        }return id;
    }
    void nearest(int id,V p,double& best,V& q,int& face)const{
        const Node& n=nodes[id];if(boxdist(p,n)>best)return;
        if(n.count){for(int i=n.start;i<n.start+n.count;i++){
            int k=order[i];V candidate=closest(p,triangles[k]);double d=norm2(candidate-p);
            if(d<best || (d==best && k<face)){best=d;q=candidate;face=k;}
        }}else{
            int a=n.left,b=n.right;if(boxdist(p,nodes[b])<boxdist(p,nodes[a]))std::swap(a,b);
            nearest(a,p,best,q,face);nearest(b,p,best,q,face);
        }
    }
    void hits(int id,V p,V d,std::vector<Hit>& out)const{
        const Node& n=nodes[id];if(!raybox(p,d,n))return;
        if(n.count){for(int i=n.start;i<n.start+n.count;i++){
            int k=order[i];const Tri& t=triangles[k];V ab=t.b-t.a,ac=t.c-t.a,h=cross(d,ac);
            double det=dot(ab,h);if(std::abs(det)<1e-15)continue;
            double inv=1./det;V s=p-t.a;double u=inv*dot(s,h);if(u < -1e-10 || u > 1+1e-10)continue;
            V q=cross(s,ab);double w=inv*dot(d,q);if(w < -1e-10 || u+w > 1+1e-10)continue;
            double distance=inv*dot(ac,q);if(distance<-1e-10)continue;
            out.push_back({distance,det<0?1:-1,k});
        }}else{hits(n.left,p,d,out);hits(n.right,p,d,out);}
    }
    bool inside(V p,std::vector<Hit>& scratch)const{
        const V directions[]={{.437,.719,.541},{-.727,.313,.611},{.217,-.818,.532}};int votes=0;
        for(V d:directions){
            d=d*(1./std::sqrt(norm2(d)));scratch.clear();hits(0,p,d,scratch);
            std::sort(scratch.begin(),scratch.end(),[](const Hit&a,const Hit&b){return a.t==b.t?a.face<b.face:a.t<b.t;});
            int count=0;
            for(size_t first=0;first<scratch.size();){
                size_t end=first+1;while(end<scratch.size() && std::abs(scratch[end].t-scratch[first].t)<=1e-8)end++;
                if(end==first+1){count+=scratch[first].sign;first=end;continue;}
                // Adjacent triangles meeting at a shared edge are one crossing.
                // Distinct coincident surface layers are separate crossings;
                // dropping one would corrupt winding in overlapping regions.
                std::vector<int> parent(end-first);std::iota(parent.begin(),parent.end(),0);
                auto find=[&](int a){while(parent[a]!=a)a=parent[a];return a;};
                for(size_t a=first;a<end;a++)for(size_t b=first;b<a;b++){
                    const Tri& ta=triangles[scratch[a].face];const Tri& tb=triangles[scratch[b].face];bool shared=false;
                    for(int va=0;va<3;va++)for(int vb=0;vb<3;vb++)shared|=ta.vertex[va]==tb.vertex[vb];
                    if(shared)parent[find(a-first)]=find(b-first);
                }
                for(size_t a=first;a<end;a++)if(find(a-first)==int(a-first))count+=scratch[a].sign;
                first=end;
            }
            votes+=count!=0;
        }return votes>=2;
    }
};
extern "C" {
void* mhr_build(const double* vertices,int64_t nv,const int64_t* faces,int64_t nf){
    if(nv<=0||nf<=0)return nullptr;
    try{return new Tree(vertices,faces,nf);}catch(...){return nullptr;}
}
void mhr_free(void* handle){delete static_cast<Tree*>(handle);}
int mhr_query(void* handle,const double* points,int64_t count,double* nearest,double* distance,int64_t* face,uint8_t* inside,int threads,int mode){
    if(!handle)return -1;const Tree& tree=*static_cast<Tree*>(handle);
    #pragma omp parallel num_threads(threads) if(count>=128)
    {
        std::vector<Hit> scratch;scratch.reserve(32);
        #pragma omp for schedule(static)
        for(int64_t i=0;i<count;i++){
            V p=readv(points+3*i),q{0,0,0};double best=std::numeric_limits<double>::infinity();int fi=-1;
            bool in=false;
            if(mode!=0)in=tree.inside(p,scratch);
            // mode 1: exterior distance, nearest only for exterior points.
            if(mode!=1 || !in){tree.nearest(0,p,best,q,fi);if(best<1e-16)in=true;}
            else best=0;
            nearest[3*i]=q.x;nearest[3*i+1]=q.y;nearest[3*i+2]=q.z;
            distance[i]=std::sqrt(best);face[i]=fi;inside[i]=in;
        }
    }return 0;
}
}
