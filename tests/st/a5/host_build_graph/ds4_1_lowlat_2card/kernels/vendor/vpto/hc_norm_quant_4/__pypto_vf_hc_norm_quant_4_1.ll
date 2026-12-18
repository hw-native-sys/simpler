; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_hc_norm_quant_4_1(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 5248
  br label %3

3:                                                ; preds = %aivscope.latch, %1
  %4 = phi i64 [ %35, %aivscope.latch ], [ 0, %1 ]
  %5 = icmp slt i64 %4, 1
  br i1 %5, label %6, label %36

6:                                                ; preds = %3
  %7 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 20)
  %8 = extractvalue { <256 x i1>, i32 } %7, 0
  %9 = extractvalue { <256 x i1>, i32 } %7, 1
  %10 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %11 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %12 = call <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32> %10, i32 16, <256 x i1> %8)
  %13 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %11, i32 1)
  br label %14

14:                                               ; preds = %18, %6
  %15 = phi i16 [ %33, %18 ], [ 0, %6 ]
  %16 = phi ptr addrspace(6) [ %32, %18 ], [ %2, %6 ]
  %17 = icmp slt i16 %15, 6
  br i1 %17, label %18, label %34

18:                                               ; preds = %14
  %19 = sext i16 %15 to i64
  %20 = mul i64 %19, 320
  %21 = add i64 %20, 1
  %22 = trunc i64 %21 to i32
  %23 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %12, i32 %22, <256 x i1> %8)
  %24 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %0, <64 x i32> %23, <256 x i1> %8)
  %25 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %24, <256 x i1> %8)
  %26 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %25, <256 x i1> %11, i32 1)
  %27 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %26, float 0x3F099999A0000000, <256 x i1> %11)
  %28 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %27, float 0x3EB0C6F7A0000000, <256 x i1> %11)
  %29 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %13, <64 x float> %28, <256 x i1> %11)
  %30 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %29, <256 x i1> %11)
  %31 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %30, <256 x i1> %11)
  %32 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %31, ptr addrspace(6) %16, i32 4, i32 5, i32 1, <256 x i1> undef)
  call void @llvm.hivm.mem.bar.vv.all()
  %33 = add i16 %15, 1
  br label %14

34:                                               ; preds = %14
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %34
  %35 = add i64 %4, 1
  br label %3, !llvm.loop !1

36:                                               ; preds = %3
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
