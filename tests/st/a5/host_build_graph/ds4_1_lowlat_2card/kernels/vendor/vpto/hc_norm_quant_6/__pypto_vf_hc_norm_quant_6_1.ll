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

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_hc_norm_quant_6_1(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr float, ptr addrspace(6) %0, i64 5248
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %35, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %36

7:                                                ; preds = %4
  %8 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 20)
  %9 = extractvalue { <256 x i1>, i32 } %8, 0
  %10 = extractvalue { <256 x i1>, i32 } %8, 1
  %11 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %12 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %13 = call <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32> %11, i32 16, <256 x i1> %9)
  %14 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %12, i32 1)
  br label %15

15:                                               ; preds = %18, %7
  %16 = phi i64 [ %33, %18 ], [ 0, %7 ]
  %17 = icmp slt i64 %16, %1
  br i1 %17, label %18, label %34

18:                                               ; preds = %15
  %19 = mul i64 %16, 320
  %20 = add i64 %19, 1
  %21 = trunc i64 %20 to i32
  %22 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %13, i32 %21, <256 x i1> %9)
  %23 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %0, <64 x i32> %22, <256 x i1> %9)
  %24 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %23, <256 x i1> %9)
  %25 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %24, <256 x i1> %12, i32 1)
  %26 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %25, float 0x3F099999A0000000, <256 x i1> %12)
  %27 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %26, float 0x3EB0C6F7A0000000, <256 x i1> %12)
  %28 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %14, <64 x float> %27, <256 x i1> %12)
  %29 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %28, <256 x i1> %12)
  %30 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %29, <256 x i1> %12)
  %31 = mul i64 %16, 4
  %32 = getelementptr i8, ptr addrspace(6) %3, i64 %31
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %30, ptr addrspace(6) %32, i32 0, i32 5, i32 0, <256 x i1> undef)
  call void @llvm.hivm.mem.bar.vv.all()
  %33 = add i64 %16, 1
  br label %15

34:                                               ; preds = %15
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %34
  %35 = add i64 %5, 1
  br label %4, !llvm.loop !1

36:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
